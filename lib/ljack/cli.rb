# frozen_string_literal: true

require "optparse"
require_relative "config"
require_relative "llm/server_manager"
require_relative "pipeline"
require_relative "proxy/server"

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
      when "setup"
        run_setup(@argv)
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
      server_manager = nil

      begin
        llm_label = prepare_llm_backend!(config) do |mgr|
          server_manager = mgr
        end

        pipeline = Ljack::Pipeline.new(config)
        pipeline.warmup
        server = Ljack::Proxy::Server.new(config: config, pipeline: pipeline)

        $stderr.puts <<~BANNER
          [ljack] Starting async SSE reverse proxy (Ruby #{RUBY_VERSION})
            listen:   #{config.listen_url}
            upstream: #{config.upstream_url}
            llm:      #{config.llm_url} (#{llm_label})

          Run Claude Code through ljack:
            ANTHROPIC_BASE_URL=#{config.listen_url} claude
        BANNER

        Signal.trap("INT") { raise Interrupt }
        Signal.trap("TERM") { raise Interrupt }

        server.run
      rescue Interrupt
        $stderr.puts "\n[ljack] Shutting down..."
      rescue Ljack::Error => e
        $stderr.puts e.message
        exit 1
      ensure
        pipeline&.shutdown
        server_manager&.stop
      end
    end

    def run_transform(args)
      config = parse_common_options(args, banner: "Usage: ljack transform [options] [TEXT]")
      text = args.empty? ? $stdin.read : args.join(" ")
      server_manager = nil

      begin
        prepare_llm_backend!(config) do |mgr|
          server_manager = mgr
        end

        pipeline = Ljack::Pipeline.new(config)
        t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        out = pipeline.transform(text)
        dt_ms = ((Process.clock_gettime(Process::CLOCK_MONOTONIC) - t0) * 1000.0).round(2)
        puts out
        $stderr.puts "[ljack] transformed in #{dt_ms} ms"
      rescue Ljack::Error => e
        $stderr.puts e.message
        exit 1
      ensure
        pipeline&.shutdown
        server_manager&.stop
      end
    end

    def run_setup(args)
      force = false
      parser = OptionParser.new do |o|
        o.banner = "Usage: ljack setup [options]"
        o.on("--force", "Re-download prebuilt llama-server even if already installed") { force = true }
        o.on("-h", "--help", "Show help") do
          puts o
          exit 0
        end
      end
      parser.parse!(args)

      existing = Ljack::Llm::ServerManager.find_binary
      if existing && !force
        puts "[ljack] llama-server is already available: #{existing}"
        spec = Ljack::Llm::ServerManager.resolve_model_spec("auto")
        puts "[ljack] Auto-selected default model for this machine: #{spec.label}"
        puts "Ready! Start proxy with:"
        puts "  ljack serve --log-rewrites"
        return
      end

      if Ljack::Llm::ServerManager.macos?
        puts <<~MSG
          [ljack] On macOS (Apple Silicon M2+), install llama.cpp with Homebrew:
            brew install llama.cpp

          Then start ljack (downloads the GGUF model automatically on first run):
            ljack serve --log-rewrites
        MSG
      elsif Ljack::Llm::ServerManager.linux? && RUBY_PLATFORM.include?("x86_64")
        vram = Ljack::Llm::ServerManager.detect_nvidia_vram_mib
        unless vram
          $stderr.puts "[ljack] Warning: NVIDIA GPU was not detected via nvidia-smi."
        end
        installed = Ljack::Llm::ServerManager.install_cuda_binary!
        spec = Ljack::Llm::ServerManager.resolve_model_spec("auto")
        puts "Ready! Installed: #{installed}"
        puts "Auto-selected model: #{spec.label}"
        puts "Start proxy with:"
        puts "  ljack serve --log-rewrites"
      else
        $stderr.puts Ljack::Llm::ServerManager.missing_binary_message
        exit 1
      end
    rescue Ljack::Error => e
      $stderr.puts e.message
      exit 1
    end

    def prepare_llm_backend!(config)
      if config.llm_url && !config.llm_url.strip.empty?
        config.llm_model = "local" if config.llm_model == "auto"
        return "external, model=#{config.llm_model}"
      end

      manager = Ljack::Llm::ServerManager.new(config)
      yield manager
      config.llm_url = manager.start
      config.no_think = manager.model_spec.no_think if config.no_think.nil?
      config.llm_model = manager.model_spec.key
      "managed llama-server, #{manager.model_spec.label}"
    end

    def parse_common_options(args, banner:)
      opts = {}

      parser = OptionParser.new do |o|
        o.banner = banner
        o.on("--listen URL", "Proxy listen URL (default: #{Config::DEFAULT_LISTEN_URL})") { |v| opts[:listen_url] = v }
        o.on("--upstream URL", "Upstream API URL (default: #{Config::DEFAULT_UPSTREAM_URL})") { |v| opts[:upstream_url] = v }
        o.on("--llm-url URL", "External OpenAI-compatible local LLM URL (e.g. http://127.0.0.1:8080/v1)") { |v| opts[:llm_url] = v }
        o.on("--model MODEL", "Model preset (auto|4b|8b), HF repo (owner/repo:Q4_K_M), or local .gguf path (default: auto)") { |v| opts[:llm_model] = v }
        o.on("--max-tokens N", Integer, "Max tokens per rewritten sentence (default: #{Config::DEFAULT_MAX_TOKENS})") { |v| opts[:max_tokens] = v }
        o.on("--llm-timeout SEC", Float, "Timeout in seconds for local LLM requests (default: #{Config::DEFAULT_LLM_TIMEOUT})") { |v| opts[:llm_timeout] = v }
        o.on("--system-prompt FILE", "Path to custom system prompt text file") do |path|
          opts[:system_prompt] = File.read(path, encoding: "UTF-8")
        end
        o.on("--[no-]think", "Enable/disable thinking tokens (default: auto per model)") { |v| opts[:no_think] = !v }
        o.on("--llama-server PATH", "Path to llama-server binary (auto-detected by default)") { |v| opts[:llama_server_bin] = v }
        o.on("--llama-port PORT", Integer, "Port for managed llama-server (default: auto free port)") { |v| opts[:llama_port] = v }
        o.on("--[no-]spec", "Enable/disable ngram-simple speculative decoding on managed llama-server (default: true)") { |v| opts[:speculative_decoding] = v }
        o.on("--log-rewrites", "Log rewritten segments to stderr") { opts[:log_rewrites] = true }
        o.on("-h", "--help", "Show help") do
          puts o
          exit 0
        end
      end
      parser.parse!(args)

      Config.new(**opts)
    end

    def help_text
      <<~HELP
        ljack #{Ljack::VERSION} - Local async SSE reverse proxy for naturalizing Japanese via local LLM

        Commands:
          ljack serve [options]          Start local SSE reverse proxy (auto-starts llama-server unless --llm-url is set)
          ljack transform [options] TEXT Transform a single text string (or stdin)
          ljack setup [options]          Check or install llama-server (auto-installs CUDA build on Linux x64)
          ljack version                  Print version
      HELP
    end
  end
end
