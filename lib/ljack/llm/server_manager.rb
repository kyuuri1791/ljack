# frozen_string_literal: true

require "fileutils"
require "json"
require "net/http"
require "open3"
require "socket"
require "uri"

module Ljack
  module Llm
    # Manages a local `llama-server` subprocess (Apple Silicon Metal / NVIDIA CUDA):
    #   - Auto-selects an optimal Qwen3 preset (`4b` on M2 Air 8-16GB, `8b` on 8GB+ NVIDIA / 24GB+ Mac)
    #   - Launches `llama-server` with GPU offload (`-ngl 99`), Flash Attention, KV-cache reuse,
    #     and lossless n-gram speculative decoding (`--spec-type ngram-simple`)
    #   - Downloads models automatically via llama.cpp's built-in `-hf` cache
    #   - Provides `install_cuda_binary!` for one-command Linux/WSL2 NVIDIA setup
    class ServerManager
      ModelSpec = Struct.new(:key, :hf_repo, :local_path, :no_think, :label, keyword_init: true)

      MODEL_PRESETS = {
        "8b" => {
          hf_repo: "unsloth/Qwen3-8B-GGUF:Q4_K_M",
          no_think: true,
          label: "Qwen3-8B (Q4_K_M, ~4.7GB)"
        },
        "4b" => {
          hf_repo: "unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M",
          no_think: false,
          label: "Qwen3-4B-Instruct-2507 (Q4_K_M, ~2.3GB)"
        }
      }.freeze

      DEFAULT_CTX_SIZE = 2048
      DEFAULT_STARTUP_TIMEOUT = 600
      MAX_REDIRECTS = 10
      GITHUB_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"

      attr_reader :config, :port, :pid, :model_spec, :binary_path, :log_path

      def initialize(config, io: $stderr)
        @config = config
        @io = io
        @pid = nil
        @port = nil
        @model_spec = nil
        @binary_path = nil
        @log_path = File.join(self.class.cache_root, "llama-server.log")
      end

      def base_url
        raise Ljack::Error, "llama-server is not started" unless @port

        "http://127.0.0.1:#{@port}/v1"
      end

      def start(startup_timeout: DEFAULT_STARTUP_TIMEOUT)
        @binary_path = self.class.find_binary(@config.llama_server_bin)
        unless @binary_path
          raise Ljack::Error, self.class.missing_binary_message
        end

        @model_spec = self.class.resolve_model_spec(@config.llm_model)
        @port = @config.llama_port || allocate_free_port

        FileUtils.mkdir_p(File.dirname(@log_path))
        cmd = build_command
        env = self.class.runtime_env(@binary_path)

        @io&.puts("[ljack] Starting llama-server (#{@model_spec.label}) on 127.0.0.1:#{@port} ...")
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

      def build_command(bin: @binary_path, port: @port, model_spec: @model_spec)
        cmd = [
          bin,
          "--host", "127.0.0.1",
          "--port", port.to_s,
          "-ngl", "99",
          "-c", DEFAULT_CTX_SIZE.to_s,
          "-np", "1",
          "-fa", "on"
        ]
        cmd.concat(["--spec-type", "ngram-simple"]) if @config.speculative_decoding

        if model_spec.local_path
          cmd.concat(["-m", model_spec.local_path])
        else
          cmd.concat(["-hf", model_spec.hf_repo])
        end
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

        def macos?
          RUBY_PLATFORM.include?("darwin")
        end

        def linux?
          RUBY_PLATFORM.include?("linux")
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

        def resolve_model_spec(model_arg, macos: macos?, mac_mem_gb: nil, nvidia_vram_mib: nil)
          raw = (model_arg.nil? || model_arg.strip.empty?) ? "auto" : model_arg.strip
          key = raw.downcase

          if key == "auto"
            key = auto_preset_key(
              macos: macos,
              mac_mem_gb: mac_mem_gb,
              nvidia_vram_mib: nvidia_vram_mib
            )
          end

          if MODEL_PRESETS.key?(key)
            preset = MODEL_PRESETS[key]
            return ModelSpec.new(
              key: key,
              hf_repo: preset[:hf_repo],
              local_path: nil,
              no_think: preset[:no_think],
              label: preset[:label]
            )
          end

          expanded = File.expand_path(raw)
          if File.file?(expanded)
            name = File.basename(expanded)
            return ModelSpec.new(
              key: name,
              hf_repo: nil,
              local_path: expanded,
              no_think: infer_no_think(name),
              label: name
            )
          end

          ModelSpec.new(
            key: raw,
            hf_repo: raw,
            local_path: nil,
            no_think: infer_no_think(raw),
            label: raw
          )
        end

        def auto_preset_key(macos: macos?, mac_mem_gb: nil, nvidia_vram_mib: nil)
          if macos
            mem_gb = mac_mem_gb.nil? ? detect_mac_memory_gb : mac_mem_gb
            mem_gb && mem_gb >= 24 ? "8b" : "4b"
          else
            vram = nvidia_vram_mib.nil? ? detect_nvidia_vram_mib : nvidia_vram_mib
            vram && vram >= 7500 ? "8b" : "4b"
          end
        end

        def detect_mac_memory_gb
          out, status = Open3.capture2("sysctl", "-n", "hw.memsize")
          return nil unless status.success?

          bytes = out.strip.to_i
          bytes > 0 ? (bytes / (1024.0**3)).round : nil
        rescue StandardError
          nil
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
          return {} unless linux?

          paths = [File.dirname(File.expand_path(binary_path))]
          paths << "/usr/lib/wsl/lib" if Dir.exist?("/usr/lib/wsl/lib")
          existing = ENV["LD_LIBRARY_PATH"].to_s
          paths << existing unless existing.empty?
          { "LD_LIBRARY_PATH" => paths.uniq.join(":") }
        end

        def missing_binary_message
          if macos?
            <<~MSG
              [ljack] `llama-server` was not found.
                Install llama.cpp via Homebrew (Apple Silicon Metal enabled automatically):
                  brew install llama.cpp
                Or point ljack to an existing server:
                  ljack serve --llm-url http://127.0.0.1:8080/v1
            MSG
          else
            <<~MSG
              [ljack] `llama-server` was not found.
                Install prebuilt CUDA llama-server automatically:
                  ljack setup
                Or point ljack to an existing server:
                  ljack serve --llm-url http://127.0.0.1:8080/v1
            MSG
          end
        end

        # Downloads prebuilt Linux x64 CUDA 12.8 llama-server + cudart into ~/.cache/ljack/llama-server/
        def install_cuda_binary!(dest_dir: managed_bin_dir, io: $stderr)
          raise Ljack::Error, "CUDA binary auto-install is only supported on Linux x86_64" unless linux? && RUBY_PLATFORM.include?("x86_64")

          io&.puts("[ljack] Fetching latest llama.cpp CUDA 12.8 release metadata...")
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

        def infer_no_think(name)
          lower = name.to_s.downcase
          return false if lower.include?("instruct-2507")

          lower.include?("qwen3")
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
                      if pct >= last_pct + 20 || downloaded == total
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

      def allocate_free_port
        server = TCPServer.new("127.0.0.1", 0)
        port = server.addr[1]
        server.close
        port
      end

      def wait_until_ready!(timeout:)
        deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + timeout
        started_at = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        hinted = false

        loop do
          reaped = Process.waitpid(@pid, Process::WNOHANG)
          if reaped
            @pid = nil
            raise Ljack::Error, "llama-server exited prematurely.\n#{tail_log}"
          end

          return true if healthy?

          now = Process.clock_gettime(Process::CLOCK_MONOTONIC)
          if !hinted && (now - started_at) >= 4.0
            hinted = true
            @io&.puts("[ljack] Waiting for llama-server (first run downloads the GGUF model to llama.cpp cache; log: #{@log_path}) ...")
          end

          if now >= deadline
            raise Ljack::Error, "Timed out waiting for llama-server on 127.0.0.1:#{@port}.\n#{tail_log}"
          end

          sleep(0.5)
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
