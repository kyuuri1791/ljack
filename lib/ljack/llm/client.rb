# frozen_string_literal: true

require "json"
require "net/http"
require "uri"
require "async"
require "async/http/client"
require "async/http/endpoint"
require "protocol/http/body/buffered"
require "protocol/http/request"

require_relative "prompt"

module Ljack
  module Llm
    # Local OpenAI-compatible HTTP client (/v1/chat/completions) for llama-server / Ollama / etc.
    #
    # Uses non-blocking Async::HTTP::Client with keep-alive when invoked inside an Async::Task,
    # and falls back to persistent Net::HTTP when invoked synchronously (e.g. `ljack transform`).
    class Client
      THINK_BLOCK_RE = /\A<think>.*?<\/think>\s*/m
      WARMUP_TEXT = "これはウォームアップ用のテスト文です。"

      attr_reader :endpoint_url, :model_name, :no_think

      def initialize(config)
        raise ArgumentError, "config.llm_url must be configured" if config.llm_url.nil? || config.llm_url.strip.empty?

        @endpoint_url = normalize_chat_url(config.llm_url)
        @uri = URI.parse(@endpoint_url)
        @model_name = (config.llm_model.nil? || config.llm_model.empty?) ? "local" : config.llm_model
        @timeout = config.llm_timeout.to_f
        @max_tokens = config.max_tokens.to_i
        @system_prompt = Prompt.resolve(config.system_prompt)
        @no_think = config.no_think.nil? ? infer_no_think(@model_name) : !!config.no_think
        @send_chat_template_kwargs = @no_think

        @async_endpoint = nil
        @async_client = nil
        @async_scheduler = nil
        @net_http = nil
      end

      # Rewrites a single masked Japanese sentence. Returns nil on transport/API error
      # so Pipeline safely falls back to the original text without interrupting the SSE stream.
      def generate(text)
        status, body = post_chat_completion(text, include_template_kwargs: @send_chat_template_kwargs)

        # Some non-llama.cpp servers (e.g. Ollama) reject llama.cpp-specific fields with 400/422.
        # Retry once without `chat_template_kwargs` and disable it for subsequent calls.
        if @send_chat_template_kwargs && (status == 400 || status == 422)
          @send_chat_template_kwargs = false
          status, body = post_chat_completion(text, include_template_kwargs: false)
        end

        unless status == 200
          $stderr.puts("[ljack llm warning] HTTP #{status} from #{@endpoint_url}: #{body.to_s[0, 200]}")
          return nil
        end

        extract_content(body)
      rescue StandardError => e
        $stderr.puts("[ljack llm warning] #{e.class}: #{e.message}")
        nil
      end

      # Pre-populates the server's KV cache for the system prompt.
      def warmup
        generate(WARMUP_TEXT)
      end

      def shutdown
        close_async_client
        close_net_http
      end

      private

      def normalize_chat_url(raw_url)
        stripped = raw_url.strip.sub(%r{/+\z}, "")
        return stripped if stripped.end_with?("/chat/completions")
        return "#{stripped}/chat/completions" if stripped.end_with?("/v1")

        "#{stripped}/v1/chat/completions"
      end

      def infer_no_think(model_name)
        name = model_name.to_s.downcase
        return false if name.include?("instruct-2507") || name.include?("4b")

        name.include?("qwen3") || name == "8b"
      end

      def build_payload(text, include_template_kwargs:)
        user_content = @no_think ? "/no_think\n#{text}" : text
        payload = {
          model: @model_name,
          messages: [
            { role: "system", content: @system_prompt },
            { role: "user", content: user_content }
          ],
          temperature: 0.0,
          max_tokens: @max_tokens,
          cache_prompt: true
        }
        payload[:chat_template_kwargs] = { enable_thinking: false } if include_template_kwargs
        JSON.generate(payload)
      end

      def post_chat_completion(text, include_template_kwargs:)
        json_body = build_payload(text, include_template_kwargs: include_template_kwargs)

        if Async::Task.current?
          post_async(json_body)
        else
          post_sync(json_body)
        end
      end

      def post_async(json_body)
        client = ensure_async_client
        req = Protocol::HTTP::Request.new(
          @async_endpoint.scheme,
          @async_endpoint.authority,
          "POST",
          @uri.request_uri,
          nil,
          Protocol::HTTP::Headers[
            "content-type" => "application/json",
            "accept" => "application/json"
          ],
          Protocol::HTTP::Body::Buffered.wrap(json_body)
        )

        Async::Task.current.with_timeout(@timeout) do
          response = client.call(req)
          begin
            [response.status, response.read.to_s]
          ensure
            response.close
          end
        end
      end

      def post_sync(json_body)
        http = ensure_net_http
        req = Net::HTTP::Post.new(
          @uri.request_uri,
          "Content-Type" => "application/json",
          "Accept" => "application/json"
        )
        req.body = json_body

        resp = http.request(req)
        [resp.code.to_i, resp.body.to_s]
      rescue IOError, Errno::EPIPE, Errno::ECONNRESET, EOFError
        close_net_http
        http = ensure_net_http
        resp = http.request(req)
        [resp.code.to_i, resp.body.to_s]
      end

      def ensure_async_client
        scheduler = Fiber.scheduler
        if @async_client && @async_scheduler == scheduler
          return @async_client
        end

        close_async_client
        @async_endpoint = Async::HTTP::Endpoint.parse(@endpoint_url)
        @async_client = Async::HTTP::Client.new(@async_endpoint)
        @async_scheduler = scheduler
        @async_client
      end

      def close_async_client
        @async_client&.close
      rescue StandardError
        nil
      ensure
        @async_client = nil
        @async_scheduler = nil
      end

      def ensure_net_http
        return @net_http if @net_http&.started?

        http = Net::HTTP.new(@uri.host, @uri.port)
        http.use_ssl = (@uri.scheme == "https")
        http.open_timeout = [@timeout, 5.0].min
        http.read_timeout = @timeout
        http.keep_alive_timeout = 60
        http.start
        @net_http = http
      end

      def close_net_http
        @net_http&.finish if @net_http&.started?
      rescue StandardError
        nil
      ensure
        @net_http = nil
      end

      def extract_content(body)
        data = JSON.parse(body)
        raw = data.dig("choices", 0, "message", "content")
        return nil unless raw.is_a?(String)

        cleaned = raw.strip.sub(THINK_BLOCK_RE, "").strip
        cleaned.empty? ? nil : cleaned
      end
    end
  end
end
