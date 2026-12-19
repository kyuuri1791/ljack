# frozen_string_literal: true

require "optparse"
require "json"
require "etc"
require_relative "config"
require_relative "model_store"
require_relative "pipeline"
require_relative "proxy/server"
require_relative "onnx/demo_model_builder"

module Ljack
  class CLI
    def self.start(argv)
      new(argv).run
    end

    def initialize(argv)
      @argv = argv.dup
    end

    def run
      cmd = @argv.shift

      case cmd
      when "serve"
        run_serve(@argv)
      when "transform"
        run_transform(@argv)
      when "download-model"
        run_download_model(@argv)
      when "demo-model"
        run_demo_model(@argv)
      when "inspect-model"
        run_inspect_model(@argv)
      when "-v", "--version", "version"
        puts "ljack #{Ljack::VERSION} (Ruby #{RUBY_VERSION})"
      when "-h", "--help", nil
        puts help_text
      else
        $stderr.puts "Unknown command: #{cmd}\n\n#{help_text}"
        exit 1
      end
    end

    private

    def run_serve(args)
      config = parse_common_options(args, banner: "Usage: ljack serve [options]")
      pipeline = Ljack::Pipeline.new(config)
      server = Ljack::Proxy::Server.new(config: config, pipeline: pipeline)

      $stderr.puts <<~BANNER
        [ljack] Starting async + Ractor SSE reverse proxy
          listen:   #{config.listen_url}
          upstream: #{config.upstream_url}
          workers:  #{config.ractor_workers.to_i > 0 ? "#{config.ractor_workers} Ractors (Ruby #{RUBY_VERSION} Ractor::Port)" : "0 (direct main-thread mode)"}
          rules:    #{config.enable_rules ? "enabled" : "disabled"}
          onnx:     #{config.enable_onnx ? "#{config.model_dir} (#{pipeline.onnx_worker.seq2seq.mode})" : "disabled"}

        Run Claude Code through ljack:
          ANTHROPIC_BASE_URL=#{config.listen_url} claude
      BANNER

      Signal.trap("INT") do
        raise Interrupt
      end

      begin
        server.run
      rescue Interrupt
        $stderr.puts "\n[ljack] Shutting down..."
      ensure
        pipeline.shutdown
      end
    end

    def run_transform(args)
      config = parse_common_options(args, banner: "Usage: ljack transform [options] [TEXT]")
      text = args.empty? ? $stdin.read : args.join(" ")

      pipeline = Ljack::Pipeline.new(config)
      begin
        t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        out = pipeline.transform(text)
        dt_ms = ((Process.clock_gettime(Process::CLOCK_MONOTONIC) - t0) * 1000.0).round(2)
        puts out
        $stderr.puts "[ljack] transformed in #{dt_ms} ms"
      ensure
        pipeline.shutdown
      end
    end

    def run_download_model(args)
      github_repo = nil
      tag = nil
      asset = Ljack::ModelStore::DEFAULT_ASSET_NAME
      dest_dir = Ljack::ModelStore.default_model_dir
      expected_sha256 = nil

      parser = OptionParser.new do |o|
        o.banner = "Usage: ljack download-model [URL] [options]"
        o.on("--github OWNER/REPO", "Download release asset from GitHub Releases (e.g. kyuuri1791/ljack)") { |v| github_repo = v }
        o.on("--tag TAG", "Release tag (default: latest release)") { |v| tag = v }
        o.on("--asset NAME", "Release asset filename (default: #{Ljack::ModelStore::DEFAULT_ASSET_NAME})") { |v| asset = v }
        o.on("--dest DIR", "Destination directory (default: #{dest_dir})") { |v| dest_dir = v }
        o.on("--sha256 HEX", "Expected SHA-256 hex digest (auto-checks <url>.sha256 if omitted)") { |v| expected_sha256 = v }
        o.on("-h", "--help", "Show help") do
          puts o
          exit 0
        end
      end
      parser.parse!(args)

      url =
        if github_repo
          Ljack::ModelStore.github_release_url(github_repo, tag: tag, asset: asset)
        else
          args.first
        end

      unless url && !url.empty?
        $stderr.puts "Provide a .tar.gz URL or --github OWNER/REPO\n\n#{parser}"
        exit 1
      end

      installed = Ljack::ModelStore.download_and_extract(
        url,
        dest_dir: dest_dir,
        expected_sha256: expected_sha256
      )
      puts "Ready! Start proxy with:"
      puts "  ljack serve --log-rewrites"
      puts "(auto-detected model: #{installed})"
    end

    def run_demo_model(args)
      dir = args.first || File.expand_path("tmp/demo_onnx_model", Dir.pwd)
      Ljack::Onnx::DemoModelBuilder.build(dir)
      puts "Generated demo ONNX Seq2Seq model in: #{dir}"
      puts "Try:"
      puts "  ljack inspect-model #{dir}"
      puts "  ljack transform --model #{dir} --no-rules '重要な点として、この機能を使用することができます。'"
      puts "  ljack serve --model #{dir} --log-rewrites"
    end

    def run_inspect_model(args)
      dir = args.first || Ljack::ModelStore.resolve_default_model_dir
      unless dir && Dir.exist?(dir)
        $stderr.puts "Usage: ljack inspect-model MODEL_DIR"
        exit 1
      end

      model = Ljack::Onnx::Seq2Seq.new(dir)
      puts JSON.pretty_generate(model.inspect_model)
    end

    def parse_common_options(args, banner:)
      opts = {}
      disable_onnx = false

      parser = OptionParser.new do |o|
        o.banner = banner
        o.on("--listen URL", "Proxy listen URL (default: #{Config::DEFAULT_LISTEN_URL})") { |v| opts[:listen_url] = v }
        o.on("--upstream URL", "Upstream API URL (default: #{Config::DEFAULT_UPSTREAM_URL})") { |v| opts[:upstream_url] = v }
        o.on("--model DIR", "ONNX Seq2Seq model directory (auto-detected if cached)") do |v|
          opts[:model_dir] = v
          opts[:enable_onnx] = true
        end
        o.on("--no-onnx", "Disable ONNX Seq2Seq even if a cached model exists (rules-only mode)") { disable_onnx = true }
        o.on("--workers N", Integer, "Number of Ractor workers (default: 2; 0 = direct main thread)") { |v| opts[:ractor_workers] = v }
        o.on("--no-rules", "Disable rule-based Japanese naturalizer") { opts[:enable_rules] = false }
        o.on("--max-new-tokens N", Integer, "Max new tokens for ONNX Seq2Seq decoding (default: 128)") { |v| opts[:max_new_tokens] = v }
        o.on("--repetition-penalty F", Float, "Repetition penalty for ONNX decoding (default: 1.0)") { |v| opts[:repetition_penalty] = v }
        o.on("--onnx-threads N", Integer, "ONNX Runtime intra-op CPU threads (default: auto up to 4)") { |v| opts[:onnx_intra_op_threads] = v }
        o.on("--log-rewrites", "Log rewritten segments to stderr") { opts[:log_rewrites] = true }
        o.on("-h", "--help", "Show help") do
          puts o
          exit 0
        end
      end
      parser.parse!(args)

      if disable_onnx
        opts[:model_dir] = nil
        opts[:enable_onnx] = false
      elsif !opts[:model_dir]
        detected = Ljack::ModelStore.resolve_default_model_dir
        if detected
          opts[:model_dir] = detected
          opts[:enable_onnx] = true
        end
      end

      if opts[:enable_onnx] && !opts[:onnx_intra_op_threads]
        opts[:onnx_intra_op_threads] = [[Etc.nprocessors / 2, 1].max, 4].min
      end

      Config.new(**opts)
    end

    def help_text
      <<~HELP
        ljack #{Ljack::VERSION} - Async + Ractor SSE reverse proxy with Pure Ruby ONNX Seq2Seq loop

        Commands:
          ljack serve [options]          Start local SSE reverse proxy (use with ANTHROPIC_BASE_URL)
          ljack transform [options] TEXT Transform a single text string (or stdin)
          ljack download-model [options] Download & cache a prebuilt ONNX model .tar.gz (GitHub Releases / URL)
          ljack demo-model [DIR]         Generate a tiny self-contained ONNX Seq2Seq demo model
          ljack inspect-model [DIR]      Inspect ONNX encoder/decoder tensor names and KV-cache mode
          ljack version                  Print version
      HELP
    end
  end
end
