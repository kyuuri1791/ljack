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
    # Local HTTP client (/v1/chat/completions) for managed llama-server.
    #
    # Uses non-blocking Async::HTTP::Client with keep-alive when invoked inside an Async::Task,
    # and falls back to persistent Net::HTTP when invoked synchronously (e.g. `ljack transform`).
    class Client
      THINK_BLOCK_RE = /\A<think>.*?<\/think>\s*/m
      TARGET_WRAP_RE = /\A<target>\s*(.*?)\s*<\/target>\z/m
      CONTEXT_LEAK_RE = /\A<context>.*?<\/context>\s*/m
      WARMUP_TEXT = "これはウォームアップ用のテスト文です。"

      attr_reader :endpoint_url, :model_name, :system_prompt

      def initialize(config)
        raise ArgumentError, "config.llm_url must be configured" if config.llm_url.nil? || config.llm_url.strip.empty?

        @endpoint_url = normalize_chat_url(config.llm_url)
        @uri = URI.parse(@endpoint_url)
        @model_name = (config.llm_model.nil? || config.llm_model.empty?) ? "local" : config.llm_model
        @timeout = config.llm_timeout.to_f
        @max_tokens = config.max_tokens.to_i
        @rewrite_bias = config.respond_to?(:rewrite_bias) ? config.rewrite_bias.to_f : 0.0
        @system_prompt = Prompt.resolve(config.system_prompt)

        @async_endpoint = nil
        @async_client = nil
        @async_scheduler = nil
        @net_http = nil
      end

      # Rewrites a single masked Japanese sentence (optionally accompanied by prior
      # context sentences). Returns nil on transport/API error so Pipeline safely falls
      # back to the original text without interrupting the SSE stream.
      def generate(text, context: nil)
        user_content = format_user_message(text, context)
        status, body = post_chat_completion(user_content, raw_text: text)

        unless status == 200
          $stderr.puts("[ljack llm warning] HTTP #{status} from #{@endpoint_url}: #{body.to_s[0, 200]}")
          return nil
        end

        extract_content(body, original_text: text)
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

      def format_user_message(text, context)
        ctx_str = Array(context).map { |s| s.to_s.strip }.reject(&:empty?).join("\n")
        return "<target>\n#{text}\n</target>" if ctx_str.empty?

        "<context>\n#{ctx_str}\n</context>\n<target>\n#{text}\n</target>"
      end

      def build_payload(user_content, raw_text: "")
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
        if @rewrite_bias.abs > 1e-6 && !raw_text.to_s.include?(Prompt::KEEP_MARKER)
          payload[:logit_bias] = { Prompt::QWEN3_KEEP_TOKEN_ID.to_s => -@rewrite_bias }
        end
        JSON.generate(payload)
      end

      def post_chat_completion(user_content, raw_text: "")
        json_body = build_payload(user_content, raw_text: raw_text)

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

      def extract_content(body, original_text: nil)
        data = JSON.parse(body)
        raw = data.dig("choices", 0, "message", "content")
        return nil unless raw.is_a?(String)

        cleaned = raw.strip.sub(THINK_BLOCK_RE, "").strip
        cleaned = cleaned.sub(CONTEXT_LEAK_RE, "").strip
        cleaned = Regexp.last_match(1).strip if cleaned =~ TARGET_WRAP_RE
        return nil if cleaned.empty?
        return original_text if cleaned == Prompt::KEEP_MARKER

        if cleaned.start_with?(Prompt::REWRITE_PREFIX)
          stripped = cleaned.sub(/\A#{Regexp.escape(Prompt::REWRITE_PREFIX)}[ \t]*/, "").strip
          return stripped.empty? ? nil : stripped
        end

        cleaned
      end
    end
  end
end
