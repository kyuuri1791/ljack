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
      WARMUP_TEXT = "これはウォームアップ用のテスト文です。"
      REWRITE_BIAS = 0.42
      MIN_EDIT_LOGPROB = -0.29

      attr_reader :endpoint_url, :system_prompt

      def initialize(config)
        raise ArgumentError, "config.llm_url must be configured" if config.llm_url.nil? || config.llm_url.strip.empty?

        @endpoint_url = normalize_chat_url(config.llm_url)
        @uri = URI.parse(@endpoint_url)
        @model_name = "local"
        @timeout = config.llm_timeout.to_f
        @max_tokens = config.max_tokens.to_i
        @system_prompt = Prompt::DEFAULT_SYSTEM_PROMPT

        @async_endpoint = nil
        @async_client = nil
        @async_scheduler = nil
        @net_http = nil
      end

      # Rewrites a single masked Japanese sentence. Returns nil on transport/API error
      # so Pipeline safely falls back to the original text without interrupting the SSE stream.
      def generate(text)
        status, body = post_chat_completion(text, raw_text: text)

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

      def build_payload(user_content, raw_text: "")
        payload = {
          model: @model_name,
          messages: [
            { role: "system", content: @system_prompt },
            { role: "user", content: user_content }
          ],
          temperature: 0.0,
          max_tokens: @max_tokens,
          cache_prompt: true,
          logprobs: true
        }
        unless raw_text.to_s.include?(Prompt::KEEP_MARKER)
          payload[:logit_bias] = { Prompt::QWEN3_KEEP_TOKEN_ID.to_s => -REWRITE_BIAS }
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
        choice = data.dig("choices", 0)
        return nil unless choice.is_a?(Hash)

        raw = choice.dig("message", "content")
        return nil unless raw.is_a?(String)

        had_wrappers = raw.lstrip.match?(THINK_BLOCK_RE) || raw.include?("<target>")
        cleaned = raw.strip.sub(THINK_BLOCK_RE, "").strip
        cleaned = Regexp.last_match(1).strip if cleaned =~ TARGET_WRAP_RE
        return nil if cleaned.empty?
        return original_text if cleaned == Prompt::KEEP_MARKER

        has_prefix = cleaned.start_with?(Prompt::REWRITE_PREFIX)
        if has_prefix
          cleaned = cleaned.sub(/\A#{Regexp.escape(Prompt::REWRITE_PREFIX)}[ \t]*/, "").strip
          return nil if cleaned.empty?
        end

        if !had_wrappers && original_text.is_a?(String) && cleaned != original_text
          content_tokens = choice.dig("logprobs", "content")
          if content_tokens.is_a?(Array) && !content_tokens.empty? &&
             !edited_tokens_confident?(original_text, cleaned, content_tokens, has_prefix: has_prefix)
            return original_text
          end
        end

        cleaned
      end

      def edited_tokens_confident?(source, candidate, content_tokens, has_prefix:)
        body_tokens = extract_body_tokens(content_tokens, has_prefix: has_prefix)
        return true if body_tokens.empty?

        edit_ranges = edited_byte_ranges(source, candidate)
        return true if edit_ranges.empty?

        byte_pos = 0
        body_tokens.each do |tok_str, lp|
          end_pos = byte_pos + tok_str.bytesize
          if !tok_str.match?(/\A[、,\s]+\z/) &&
             edit_ranges.any? { |r_start, r_end| [byte_pos, r_start].max < [end_pos, r_end].min }
            return false if lp < MIN_EDIT_LOGPROB
          end
          byte_pos = end_pos
        end

        true
      end

      def extract_body_tokens(content_tokens, has_prefix:)
        tokens = []
        skipped_prefix = !has_prefix

        content_tokens.each do |t|
          next unless t.is_a?(Hash)

          ts = t["token"].to_s
          lp = t["logprob"].to_f
          if !skipped_prefix
            next unless ts.include?(Prompt::REWRITE_PREFIX)

            skipped_prefix = true
            rem = ts.split(Prompt::REWRITE_PREFIX, 2)[1].to_s.sub(/\A[ \t]+/, "")
            tokens << [rem, lp] unless rem.empty?
          elsif !ts.empty?
            tokens << [ts, lp]
          end
        end

        tokens
      end

      def edited_byte_ranges(source, candidate)
        src_chars = source.chars
        cand_chars = candidate.chars
        n = src_chars.length
        m = cand_chars.length
        return [] if m.zero?

        # Exact DP LCS for typical sentence sizes; prefix/suffix fallback for very long lines
        copied = Array.new(m, false)
        deleted_before = Array.new(m, false)
        if n * m <= 40_000
          dp = Array.new(n + 1) { Array.new(m + 1, 0) }
          (n - 1).downto(0) do |i|
            (m - 1).downto(0) do |j|
              dp[i][j] = if src_chars[i] == cand_chars[j]
                           dp[i + 1][j + 1] + 1
                         else
                           dp[i + 1][j] >= dp[i][j + 1] ? dp[i + 1][j] : dp[i][j + 1]
                         end
            end
          end

          i = 0
          j = 0
          saw_delete = false
          while i < n && j < m
            if src_chars[i] == cand_chars[j]
              copied[j] = true
              deleted_before[j] = true if saw_delete
              saw_delete = false
              i += 1
              j += 1
            elsif dp[i + 1][j] >= dp[i][j + 1]
              saw_delete = true
              i += 1
            else
              saw_delete = false
              j += 1
            end
          end
        else
          pref = 0
          pref += 1 while pref < n && pref < m && src_chars[pref] == cand_chars[pref]
          pref.times { |k| copied[k] = true }
          suff = 0
          while (pref + suff) < n && (pref + suff) < m && src_chars[n - 1 - suff] == cand_chars[m - 1 - suff]
            copied[m - 1 - suff] = true
            suff += 1
          end
        end

        ranges = []
        byte_offset = 0
        cand_chars.each_with_index do |ch, idx|
          ch_bytes = ch.bytesize
          if !copied[idx] || deleted_before[idx]
            if !ranges.empty? && ranges.last[1] == byte_offset
              ranges.last[1] = byte_offset + ch_bytes
            else
              ranges << [byte_offset, byte_offset + ch_bytes]
            end
          end
          byte_offset += ch_bytes
        end

        # Include 1 right-boundary byte after each edited span so ungrammatical joins (e.g. `防ぐ、`) are checked
        total_bytes = byte_offset
        ranges.map { |s_b, e_b| [s_b, [e_b + 1, total_bytes].min] }
      end
    end
  end
end
