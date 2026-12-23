# frozen_string_literal: true

require "optparse"
require_relative "config"
require_relative "llm/server_manager"
require_relative "markdown/stream_rewriter"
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
        out = Ljack::Markdown::StreamRewriter.rewrite(
          text,
          transformer: ->(seg, context: nil) { pipeline.transform(seg, context: context) },
          delimiters: config.sentence_delimiters,
          max_buffer_chars: config.max_buffer_chars,
          context_sentences: config.context_sentences
        )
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
        o.on("--force", "Re-download llama-server, model, and LoRA adapter even if cached") { force = true }
        o.on("-h", "--help", "Show help") do
          puts o
          exit 0
        end
      end
      parser.parse!(args)

      existing = Ljack::Llm::ServerManager.find_binary
      if existing && !force
        puts "[ljack] llama-server is already available: #{existing}"
      else
        if Ljack::Llm::ServerManager.linux? && !Ljack::Llm::ServerManager.detect_nvidia_vram_mib
          $stderr.puts "[ljack] Warning: NVIDIA GPU was not detected via nvidia-smi."
        end
        installed = Ljack::Llm::ServerManager.install_binary!
        puts "[ljack] Installed llama-server: #{installed}"
      end

      spec = Ljack::Llm::ServerManager.resolve_model_spec
      model_path = Ljack::Llm::ServerManager.download_model!(spec, force: force)
      puts "[ljack] Base model ready: #{model_path}"

      lora = Ljack::Llm::ServerManager.download_lora!(asset: spec.default_lora_asset, force: force)
      puts "[ljack] LoRA adapter ready: #{lora}"

      puts "Ready! Start proxy with:"
      puts "  ljack serve --log-rewrites"
    rescue Ljack::Error => e
      $stderr.puts e.message
      exit 1
    end

    def prepare_llm_backend!(config)
      manager = Ljack::Llm::ServerManager.new(config)
      yield manager
      config.llm_url = manager.start
      config.llm_model = manager.model_spec.filename
      config.lora_path = manager.lora_path
      lora_tag = manager.lora_path ? " + LoRA" : ""
      "llama-server, #{manager.model_spec.label}#{lora_tag}"
    end

    def parse_common_options(args, banner:)
      opts = {}

      parser = OptionParser.new do |o|
        o.banner = banner
        o.on("--listen URL", "Proxy listen URL (default: #{Config::DEFAULT_LISTEN_URL})") { |v| opts[:listen_url] = v }
        o.on("--upstream URL", "Upstream API URL (default: #{Config::DEFAULT_UPSTREAM_URL})") { |v| opts[:upstream_url] = v }
        o.on("--model PATH", "Path to a custom local .gguf model (default: cached Qwen3-4B-Instruct-2507 Q6_K)") { |v| opts[:llm_model] = v }
        o.on("--lora PATH", "Path to a custom GGUF LoRA adapter (default: cached ljack LoRA)") { |v| opts[:lora_path] = v }
        o.on("--context-sentences N", Integer, "Number of prior sentences passed as context (default: 2, 0 to disable)") { |v| opts[:context_sentences] = v }
        o.on("--rewrite-bias FLOAT", Float, "Logit penalty against passthrough marker to rewrite more actively (default: #{Config::DEFAULT_REWRITE_BIAS})") { |v| opts[:rewrite_bias] = v }
        o.on("--max-tokens N", Integer, "Max tokens per rewritten sentence (default: #{Config::DEFAULT_MAX_TOKENS})") { |v| opts[:max_tokens] = v }
        o.on("--llm-timeout SEC", Float, "Timeout in seconds for local LLM requests (default: #{Config::DEFAULT_LLM_TIMEOUT})") { |v| opts[:llm_timeout] = v }
        o.on("--system-prompt FILE", "Path to custom system prompt text file") do |path|
          opts[:system_prompt] = File.read(path, encoding: "UTF-8")
        end
        o.on("--llama-server PATH", "Path to llama-server binary (auto-detected by default)") { |v| opts[:llama_server_bin] = v }
        o.on("--llama-port PORT", Integer, "Port for managed llama-server (default: auto free port)") { |v| opts[:llama_port] = v }
        o.on("--[no-]spec", "Enable/disable ngram-simple speculative decoding on llama-server (default: true)") { |v| opts[:speculative_decoding] = v }
        o.on("--[no-]rewrite-tools", "Enable/disable naturalizing MCP, .md Write/Edit, and gh/git tool arguments (default: true)") { |v| opts[:rewrite_tools] = v }
        o.on("--log-rewrites", "Log rewritten and guard-rejected segments to stderr") { opts[:log_rewrites] = true }
        o.on("--dump-corpus FILE", "Append observed Japanese sentences and rewrites as JSONL to FILE") { |v| opts[:dump_corpus_path] = v }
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
          ljack serve [options]          Start local SSE reverse proxy (auto-downloads assets on first run)
          ljack transform [options] TEXT Transform a single text string (or stdin)
          ljack setup [options]          Pre-download or refresh (--force) llama-server, model, and LoRA into ~/.cache/ljack/
          ljack version                  Print version
      HELP
    end
  end
end
