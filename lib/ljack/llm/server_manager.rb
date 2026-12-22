# frozen_string_literal: true

require "digest"
require "fileutils"
require "json"
require "net/http"
require "open3"
require "socket"
require "uri"

module Ljack
  module Llm
    # Manages the local `llama-server` subprocess (Apple Silicon Metal / NVIDIA CUDA)
    # and automatic asset caching under `~/.cache/ljack/`:
    #   - `ljack serve` / `transform` automatically download missing default assets
    #     (`llama-server`, Qwen3-4B-Instruct-2507 Q6_K, and the fine-tuned ljack LoRA)
    #     on first run, then start strictly offline from local cache on subsequent runs
    #   - `ljack setup` explicitly pre-downloads or refreshes (`--force`) cached assets
    class ServerManager
      ModelSpec = Struct.new(:filename, :download_url, :local_path, :label, :default_lora_asset, keyword_init: true)

      DEFAULT_MODEL_FILENAME = "Qwen3-4B-Instruct-2507-Q6_K.gguf"
      DEFAULT_MODEL_URL = "https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q6_K.gguf"
      DEFAULT_MODEL_LABEL = "Qwen3-4B-Instruct-2507 (Q6_K, ~3.1GB)"
      DEFAULT_LORA_ASSET = "ljack-qwen3-4b-lora.gguf"

      CTX_SIZE = 1024
      DEFAULT_STARTUP_TIMEOUT = 120
      MAX_REDIRECTS = 10
      GITHUB_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"

      attr_reader :config, :port, :pid, :model_spec, :binary_path, :lora_path, :log_path

      def initialize(config, io: $stderr)
        @config = config
        @io = io
        @pid = nil
        @port = nil
        @model_spec = nil
        @binary_path = nil
        @lora_path = nil
        @log_path = File.join(self.class.cache_root, "llama-server.log")
      end

      def base_url
        raise Ljack::Error, "llama-server is not started" unless @port

        "http://127.0.0.1:#{@port}/v1"
      end

      def ensure_assets!
        @binary_path = ensure_binary!
        @model_spec = ensure_model!
        @lora_path = ensure_lora!
        [@binary_path, @model_spec, @lora_path]
      end

      def start(startup_timeout: DEFAULT_STARTUP_TIMEOUT)
        ensure_assets!
        @port = @config.llama_port || allocate_free_port

        FileUtils.mkdir_p(File.dirname(@log_path))
        cmd = build_command
        env = self.class.runtime_env(@binary_path)

        lora_note = @lora_path ? " + LoRA (#{File.basename(@lora_path)})" : ""
        @io&.puts("[ljack] Starting llama-server (#{@model_spec.label}#{lora_note}) on 127.0.0.1:#{@port} ...")
        @pid = Process.spawn(env, *cmd, [:out, :err] => [@log_path, "w"])

        wait_until_ready!(timeout: startup_timeout)
        base_url
      rescue StandardError
        stop
        raise
      end

      def stop
        return unless @pid

        pid_to_stop = @pid
        @pid = nil

        begin
          Process.kill("TERM", pid_to_stop)
        rescue Errno::ESRCH
          return
        end

        deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + 5.0
        loop do
          reaped = Process.waitpid(pid_to_stop, Process::WNOHANG)
          return if reaped

          break if Process.clock_gettime(Process::CLOCK_MONOTONIC) >= deadline

          sleep(0.1)
        end

        begin
          Process.kill("KILL", pid_to_stop)
          Process.waitpid(pid_to_stop)
        rescue Errno::ESRCH, Errno::ECHILD
          nil
        end
      end

      def build_command(bin: @binary_path, port: @port, model_spec: @model_spec, lora_path: @lora_path)
        cmd = [
          bin,
          "--host", "127.0.0.1",
          "--port", port.to_s,
          "-ngl", "99",
          "-c", CTX_SIZE.to_s,
          "-np", "1",
          "-fa", "on"
        ]
        cmd.concat(["--spec-type", "ngram-simple"]) if @config.speculative_decoding
        cmd.concat(["--lora", lora_path]) if lora_path && !lora_path.empty?
        cmd.concat(["-m", model_spec.local_path])
        cmd
      end

      class << self
        def cache_root
          base = ENV["XDG_CACHE_HOME"]
          base = File.join(Dir.home, ".cache") if base.nil? || base.empty?
          File.join(base, "ljack")
        end

        def managed_bin_dir
          File.join(cache_root, "llama-server")
        end

        def managed_binary_path
          File.join(managed_bin_dir, "llama-server")
        end

        def models_cache_dir
          File.join(cache_root, "models")
        end

        def lora_cache_dir
          File.join(cache_root, "lora")
        end

        def default_lora_path(asset = DEFAULT_LORA_ASSET)
          File.join(lora_cache_dir, asset)
        end

        def macos?
          RUBY_PLATFORM.include?("darwin")
        end

        def linux?
          RUBY_PLATFORM.include?("linux")
        end

        def arm64?
          RUBY_PLATFORM.include?("arm64") || RUBY_PLATFORM.include?("aarch64")
        end

        def x86_64?
          RUBY_PLATFORM.include?("x86_64")
        end

        def find_binary(explicit = nil)
          candidates = [explicit, ENV["LJACK_LLAMA_SERVER"]].compact.reject(&:empty?)
          candidates.each do |path|
            expanded = File.expand_path(path)
            return expanded if File.executable?(expanded) && !File.directory?(expanded)
          end

          ENV.fetch("PATH", "").split(File::PATH_SEPARATOR).each do |dir|
            next if dir.empty?

            path = File.join(dir, "llama-server")
            return path if File.executable?(path) && !File.directory?(path)
          end

          extra_paths = [
            "/opt/homebrew/bin/llama-server",
            "/usr/local/bin/llama-server",
            managed_binary_path
          ]
          extra_paths.find { |path| File.executable?(path) && !File.directory?(path) }
        end

        def resolve_model_spec(model_arg = nil)
          if model_arg.nil? || model_arg.strip.empty?
            return ModelSpec.new(
              filename: DEFAULT_MODEL_FILENAME,
              download_url: DEFAULT_MODEL_URL,
              local_path: File.join(models_cache_dir, DEFAULT_MODEL_FILENAME),
              label: DEFAULT_MODEL_LABEL,
              default_lora_asset: DEFAULT_LORA_ASSET
            )
          end

          expanded = File.expand_path(model_arg.strip)
          name = File.basename(expanded)
          ModelSpec.new(
            filename: name,
            download_url: nil,
            local_path: expanded,
            label: name,
            default_lora_asset: nil
          )
        end

        def detect_nvidia_vram_mib
          out, status = Open3.capture2(
            "nvidia-smi",
            "--query-gpu=memory.total",
            "--format=csv,noheader,nounits"
          )
          return nil unless status.success?

          values = out.lines.map { |l| l.strip.to_i }.select { |v| v > 0 }
          values.max
        rescue StandardError
          nil
        end

        def runtime_env(binary_path)
          dir = File.dirname(File.expand_path(binary_path))
          if linux?
            paths = [dir]
            paths << "/usr/lib/wsl/lib" if Dir.exist?("/usr/lib/wsl/lib")
            existing = ENV["LD_LIBRARY_PATH"].to_s
            paths << existing unless existing.empty?
            { "LD_LIBRARY_PATH" => paths.uniq.join(":") }
          elsif macos?
            paths = [dir]
            existing = ENV["DYLD_LIBRARY_PATH"].to_s
            paths << existing unless existing.empty?
            { "DYLD_LIBRARY_PATH" => paths.uniq.join(":") }
          else
            {}
          end
        end

        def lora_release_url(repo: Config::DEFAULT_LORA_REPO, asset: DEFAULT_LORA_ASSET, tag: nil)
          if tag && !tag.empty?
            "https://github.com/#{repo}/releases/download/#{tag}/#{asset}"
          else
            "https://github.com/#{repo}/releases/latest/download/#{asset}"
          end
        end

        def download_model!(model_spec = resolve_model_spec, force: false, io: $stderr)
          dest_path = model_spec.local_path
          return dest_path if File.file?(dest_path) && !force

          unless model_spec.download_url
            raise Ljack::Error, "No download URL for custom model path: #{dest_path}"
          end

          FileUtils.mkdir_p(File.dirname(dest_path))
          tmp_path = "#{dest_path}.#{Process.pid}.tmp"

          begin
            io&.puts("[ljack] Downloading base model (#{model_spec.label}) from #{model_spec.download_url} ...")
            download_file(model_spec.download_url, tmp_path, io: io)
            FileUtils.mv(tmp_path, dest_path)
            io&.puts("[ljack] Saved base model to #{dest_path}")
            dest_path
          ensure
            FileUtils.rm_f(tmp_path)
          end
        end

        def download_lora!(asset: DEFAULT_LORA_ASSET, repo: Config::DEFAULT_LORA_REPO, dest_path: default_lora_path(asset), tag: "v#{Ljack::VERSION}", force: false, io: $stderr)
          return dest_path if File.file?(dest_path) && !force

          candidate_urls = []
          candidate_urls << lora_release_url(repo: repo, asset: asset, tag: tag) if tag && !tag.empty?
          candidate_urls << lora_release_url(repo: repo, asset: asset, tag: nil)
          candidate_urls.uniq!

          FileUtils.mkdir_p(File.dirname(dest_path))
          tmp_path = "#{dest_path}.#{Process.pid}.tmp"

          begin
            used_url = nil
            last_err = nil

            candidate_urls.each_with_index do |url, idx|
              begin
                io&.puts("[ljack] Downloading LoRA adapter (#{asset}) from #{url} ...")
                download_file(url, tmp_path, io: io)
                used_url = url
                break
              rescue Ljack::Error => e
                FileUtils.rm_f(tmp_path)
                last_err = e
                raise unless e.message.include?("HTTP 404") && idx < candidate_urls.length - 1
              end
            end

            raise last_err unless used_url

            checksum = fetch_sidecar_sha256("#{used_url}.sha256")
            if checksum
              actual = Digest::SHA256.file(tmp_path).hexdigest
              unless actual == checksum
                raise Ljack::Error, "SHA-256 mismatch for #{asset}: expected #{checksum}, got #{actual}"
              end
              io&.puts("[ljack] LoRA SHA-256 verified: #{actual}")
            end

            FileUtils.mv(tmp_path, dest_path)
            io&.puts("[ljack] Saved LoRA adapter to #{dest_path}")
            dest_path
          ensure
            FileUtils.rm_f(tmp_path)
          end
        end

        def missing_binary_message
          <<~MSG
            [ljack] `llama-server` was not found.
              Download llama-server, base model, and LoRA adapter with:
                ljack setup
          MSG
        end

        def missing_model_message(model_spec)
          if model_spec.download_url
            <<~MSG
              [ljack] Base model not found at #{model_spec.local_path}.
                Download required assets with:
                  ljack setup
            MSG
          else
            "[ljack] Specified model file not found: #{model_spec.local_path}"
          end
        end

        def missing_lora_message(path)
          <<~MSG
            [ljack] LoRA adapter not found at #{path}.
              Download required assets with:
                ljack setup
          MSG
        end

        def install_binary!(dest_dir: managed_bin_dir, io: $stderr)
          if macos? && arm64?
            install_macos_arm64_binary!(dest_dir: dest_dir, io: io)
          elsif linux? && x86_64?
            install_cuda_binary!(dest_dir: dest_dir, io: io)
          else
            raise Ljack::Error, "Auto-install is supported on macOS (Apple Silicon) and Linux x86_64 (NVIDIA CUDA)."
          end
        end

        def install_macos_arm64_binary!(dest_dir: managed_bin_dir, io: $stderr)
          io&.puts("[ljack] Fetching latest llama.cpp macOS arm64 (Metal) release metadata...")
          bin_asset, tag = fetch_latest_macos_arm64_asset

          tmp_root = "#{dest_dir}.install.#{Process.pid}.tmp"
          FileUtils.rm_rf(tmp_root)
          FileUtils.mkdir_p(tmp_root)

          begin
            bin_tar = File.join(tmp_root, bin_asset["name"])
            io&.puts("[ljack] Downloading #{bin_asset['name']} (#{tag})...")
            download_file(bin_asset["browser_download_url"], bin_tar, io: io)

            extract_dir = File.join(tmp_root, "extract")
            FileUtils.mkdir_p(extract_dir)
            io&.puts("[ljack] Extracting archive...")
            raise Ljack::Error, "Failed to extract #{bin_tar}" unless system("tar", "-xzf", bin_tar, "-C", extract_dir)

            llama_server_path = Dir.glob(File.join(extract_dir, "**", "llama-server")).find { |p| File.file?(p) }
            raise Ljack::Error, "llama-server binary not found inside archive" unless llama_server_path

            src_bin_dir = File.dirname(llama_server_path)
            FileUtils.mkdir_p(File.dirname(dest_dir))
            FileUtils.rm_rf(dest_dir)
            FileUtils.mv(src_bin_dir, dest_dir)
            installed = File.join(dest_dir, "llama-server")
            FileUtils.chmod(0o755, installed)
            system("xattr", "-dr", "com.apple.quarantine", dest_dir, out: File::NULL, err: File::NULL)
            io&.puts("[ljack] Installed llama-server (#{tag}) to #{installed}")
            installed
          ensure
            FileUtils.rm_rf(tmp_root)
          end
        end

        def install_cuda_binary!(dest_dir: managed_bin_dir, io: $stderr)
          raise Ljack::Error, "CUDA binary auto-install is only supported on Linux x86_64" unless linux? && x86_64?

          io&.puts("[ljack] Fetching latest llama.cpp CUDA 12.x release metadata...")
          bin_asset, cudart_asset, tag = fetch_latest_cuda_assets

          tmp_root = "#{dest_dir}.install.#{Process.pid}.tmp"
          FileUtils.rm_rf(tmp_root)
          FileUtils.mkdir_p(tmp_root)

          begin
            bin_tar = File.join(tmp_root, bin_asset["name"])
            cudart_tar = File.join(tmp_root, cudart_asset["name"])

            io&.puts("[ljack] Downloading #{bin_asset['name']} (#{tag})...")
            download_file(bin_asset["browser_download_url"], bin_tar, io: io)

            io&.puts("[ljack] Downloading #{cudart_asset['name']} (#{tag})...")
            download_file(cudart_asset["browser_download_url"], cudart_tar, io: io)

            extract_dir = File.join(tmp_root, "extract")
            FileUtils.mkdir_p(extract_dir)
            io&.puts("[ljack] Extracting archives...")
            raise Ljack::Error, "Failed to extract #{bin_tar}" unless system("tar", "-xzf", bin_tar, "-C", extract_dir)
            raise Ljack::Error, "Failed to extract #{cudart_tar}" unless system("tar", "-xzf", cudart_tar, "-C", extract_dir)

            llama_server_path = Dir.glob(File.join(extract_dir, "**", "llama-server")).find { |p| File.file?(p) }
            raise Ljack::Error, "llama-server binary not found inside archive" unless llama_server_path

            src_bin_dir = File.dirname(llama_server_path)
            Dir.glob(File.join(extract_dir, "cudart-*", "*.so*")).each do |so_path|
              FileUtils.cp(so_path, src_bin_dir) unless File.exist?(File.join(src_bin_dir, File.basename(so_path)))
            end

            FileUtils.mkdir_p(File.dirname(dest_dir))
            FileUtils.rm_rf(dest_dir)
            FileUtils.mv(src_bin_dir, dest_dir)
            installed = File.join(dest_dir, "llama-server")
            FileUtils.chmod(0o755, installed)
            io&.puts("[ljack] Installed llama-server (#{tag}) to #{installed}")
            installed
          ensure
            FileUtils.rm_rf(tmp_root)
          end
        end

        private

        def fetch_sidecar_sha256(url)
          body = http_get_body(url)
          hex = body.strip.split(/\s+/).first
          hex.downcase if hex && hex.match?(/\A[0-9a-fA-F]{64}\z/)
        rescue StandardError
          nil
        end

        def fetch_latest_macos_arm64_asset
          body = http_get_body(GITHUB_RELEASES_API)
          releases = JSON.parse(body)

          releases.each do |rel|
            assets = rel["assets"] || []
            bin_asset = assets.find { |a| a["name"] =~ /\Allama-b\d+-bin-macos-arm64\.tar\.gz\z/ }
            return [bin_asset, rel["tag_name"]] if bin_asset
          end

          raise Ljack::Error, "Could not find macOS arm64 release asset in ggml-org/llama.cpp"
        end

        def fetch_latest_cuda_assets
          body = http_get_body(GITHUB_RELEASES_API)
          releases = JSON.parse(body)

          releases.each do |rel|
            assets = rel["assets"] || []
            bin_asset = assets.find { |a| a["name"] =~ /\Allama-b\d+-bin-ubuntu-cuda-12\.\d+-x64\.tar\.gz\z/ }
            cudart_asset = assets.find { |a| a["name"] =~ /\Acudart-llama-b\d+-bin-ubuntu-cuda-12\.\d+-x64\.tar\.gz\z/ }
            return [bin_asset, cudart_asset, rel["tag_name"]] if bin_asset && cudart_asset
          end

          raise Ljack::Error, "Could not find Linux CUDA 12.x release assets in ggml-org/llama.cpp"
        end

        def http_get_body(url, redirects_left: MAX_REDIRECTS)
          raise Ljack::Error, "Too many HTTP redirects" if redirects_left <= 0

          uri = URI.parse(url)
          http = Net::HTTP.new(uri.host, uri.port)
          http.use_ssl = (uri.scheme == "https")
          http.open_timeout = 15
          http.read_timeout = 60

          req = Net::HTTP::Get.new(uri.request_uri)
          req["User-Agent"] = "ljack/#{Ljack::VERSION}"
          req["Accept"] = "application/vnd.github+json"

          resp = http.start { |c| c.request(req) }
          case resp
          when Net::HTTPRedirection
            http_get_body(URI.join(url, resp["location"]).to_s, redirects_left: redirects_left - 1)
          when Net::HTTPSuccess
            resp.body
          else
            raise Ljack::Error, "HTTP #{resp.code} while fetching #{url}"
          end
        end

        def download_file(url, dest_path, io: $stderr, redirects_left: MAX_REDIRECTS)
          raise Ljack::Error, "Too many HTTP redirects while downloading #{url}" if redirects_left <= 0

          uri = URI.parse(url)
          http = Net::HTTP.new(uri.host, uri.port)
          http.use_ssl = (uri.scheme == "https")
          http.open_timeout = 15
          http.read_timeout = 120

          req = Net::HTTP::Get.new(uri.request_uri)
          req["User-Agent"] = "ljack/#{Ljack::VERSION}"

          http.start do |conn|
            conn.request(req) do |resp|
              case resp
              when Net::HTTPRedirection
                return download_file(URI.join(url, resp["location"]).to_s, dest_path, io: io, redirects_left: redirects_left - 1)
              when Net::HTTPSuccess
                total = resp["content-length"]&.to_i
                downloaded = 0
                last_pct = 0
                File.open(dest_path, "wb") do |file|
                  resp.read_body do |chunk|
                    file.write(chunk)
                    downloaded += chunk.bytesize
                    if io && total && total > 0
                      pct = (downloaded * 100) / total
                      if pct >= last_pct + 10 || downloaded == total
                        last_pct = pct
                        mb = (downloaded / (1024.0 * 1024.0)).round(1)
                        total_mb = (total / (1024.0 * 1024.0)).round(1)
                        io.puts("[ljack]   #{pct}% (#{mb} / #{total_mb} MB)")
                      end
                    end
                  end
                end
              else
                raise Ljack::Error, "HTTP #{resp.code} while downloading #{url}"
              end
            end
          end

          dest_path
        end
      end

      private

      def ensure_binary!
        if @config.llama_server_bin && !@config.llama_server_bin.strip.empty?
          expanded = File.expand_path(@config.llama_server_bin)
          unless File.executable?(expanded) && !File.directory?(expanded)
            raise Ljack::Error, "Specified llama-server binary not found or not executable: #{expanded}"
          end
          return expanded
        end

        found = self.class.find_binary
        return found if found

        @io&.puts("[ljack] First-time setup: `llama-server` not found; installing into #{self.class.managed_bin_dir} ...")
        if self.class.linux? && !self.class.detect_nvidia_vram_mib
          @io&.puts("[ljack] Warning: NVIDIA GPU was not detected via nvidia-smi.")
        end
        self.class.install_binary!(io: @io)
      end

      def ensure_model!
        spec = self.class.resolve_model_spec(@config.llm_model)
        return spec if File.file?(spec.local_path)

        unless spec.download_url
          raise Ljack::Error, self.class.missing_model_message(spec)
        end

        @io&.puts("[ljack] First-time setup: base model not cached; downloading to #{spec.local_path} ...")
        self.class.download_model!(spec, force: false, io: @io)
        spec
      end

      def ensure_lora!
        if @config.lora_path && !@config.lora_path.strip.empty?
          expanded = File.expand_path(@config.lora_path)
          unless File.file?(expanded)
            raise Ljack::Error, "Specified LoRA adapter file not found: #{expanded}"
          end
          return expanded
        end

        asset = @model_spec.default_lora_asset
        return nil unless asset

        cached = self.class.default_lora_path(asset)
        return cached if File.file?(cached)

        @io&.puts("[ljack] First-time setup: LoRA adapter not cached; downloading to #{cached} ...")
        self.class.download_lora!(asset: asset, repo: @config.lora_repo, dest_path: cached, force: false, io: @io)
      end

      def allocate_free_port
        server = TCPServer.new("127.0.0.1", 0)
        port = server.addr[1]
        server.close
        port
      end

      def wait_until_ready!(timeout:)
        deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + timeout

        loop do
          reaped = Process.waitpid(@pid, Process::WNOHANG)
          if reaped
            @pid = nil
            raise Ljack::Error, "llama-server exited prematurely.\n#{tail_log}"
          end

          return true if healthy?

          if Process.clock_gettime(Process::CLOCK_MONOTONIC) >= deadline
            raise Ljack::Error, "Timed out waiting for llama-server on 127.0.0.1:#{@port}.\n#{tail_log}"
          end

          sleep(0.25)
        end
      end

      def healthy?
        http = Net::HTTP.new("127.0.0.1", @port)
        http.open_timeout = 1
        http.read_timeout = 2
        resp = http.get("/health")
        resp.code.to_i == 200
      rescue StandardError
        false
      end

      def tail_log(lines = 25)
        return "(no log file at #{@log_path})" unless File.exist?(@log_path)

        content = File.readlines(@log_path, encoding: "UTF-8", invalid: :replace, undef: :replace)
        "Recent llama-server log (#{@log_path}):\n#{content.last(lines).join}"
      end
    end
  end
end
