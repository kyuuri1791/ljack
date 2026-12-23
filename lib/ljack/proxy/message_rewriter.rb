# frozen_string_literal: true

require "json"
require_relative "../markdown/stream_rewriter"
require_relative "../tools/policy"
require_relative "../tools/json_stream_rewriter"
require_relative "../tools/buffered_rewriter"

module Ljack
  module Proxy
    # Rewrites non-streaming (`stream: false`, `application/json`) Anthropic `/v1/messages`
    # responses using the exact same `Markdown::StreamRewriter` and `Tools::Policy` rules
    # as SSE streams, while leaving `thinking` blocks and pure-JSON classifier outputs untouched.
    class MessageRewriter
      def initialize(transformer:, delimiters: /[。！？\n]/, max_buffer_chars: 400, context_sentences: 2, tool_policy: nil)
        @transformer = transformer
        @delimiters = delimiters
        @max_buffer_chars = max_buffer_chars
        @context_sentences = context_sentences.to_i
        @tool_policy = tool_policy || Tools::Policy.new(enabled: true)
      end

      def rewrite_body(body_bytes)
        return body_bytes if body_bytes.nil? || body_bytes.empty?

        parsed = JSON.parse(body_bytes)
        return body_bytes unless parsed.is_a?(Hash) && parsed["type"] == "message" && parsed["content"].is_a?(Array)

        changed = false
        new_content = parsed["content"].map do |block|
          next block unless block.is_a?(Hash)

          case block["type"]
          when "text"
            rewritten_block = rewrite_text_block(block)
            changed = true unless rewritten_block.equal?(block)
            rewritten_block
          when "tool_use"
            rewritten_block = rewrite_tool_use_block(block)
            changed = true unless rewritten_block.equal?(block)
            rewritten_block
          else
            block
          end
        end

        return body_bytes unless changed

        JSON.generate(parsed.merge("content" => new_content))
      rescue JSON::ParserError, EncodingError
        body_bytes
      end

      private

      def build_markdown_rewriter(initial_fence: nil)
        Markdown::StreamRewriter.new(
          transformer: @transformer,
          delimiters: @delimiters,
          max_buffer_chars: @max_buffer_chars,
          context_sentences: @context_sentences,
          initial_fence: initial_fence
        )
      end

      def rewrite_text_block(block)
        text = block["text"]
        return block unless text.is_a?(String) && !text.strip.empty?
        return block if whole_json_document?(text)

        rewriter = build_markdown_rewriter
        rewritten = rewriter.feed(text) + rewriter.finish
        rewritten == text ? block : block.merge("text" => rewritten)
      end

      def rewrite_tool_use_block(block)
        tool_name = block["name"].to_s
        input = block["input"]
        return block unless input.is_a?(Hash) && !input.empty?

        mode = @tool_policy.mode_for_tool(tool_name)
        return block if mode == :passthrough

        raw_json = JSON.generate(input)
        md_factory = ->(initial_fence: nil) { build_markdown_rewriter(initial_fence: initial_fence) }

        rewritten_json = case mode
                         when :stream_json
                           r = Tools::JsonStreamRewriter.new(
                             field_strategy: ->(path, obs) { @tool_policy.field_strategy(tool_name, path, obs) },
                             markdown_rewriter_factory: -> { md_factory.call }
                           )
                           r.feed(raw_json) + r.finish
                         when :buffered_write, :buffered_edit, :buffered_bash
                           r = Tools::BufferedRewriter.new(mode: mode, markdown_rewriter_factory: md_factory)
                           (r.feed(raw_json) || "") + (r.finish || "")
                         end

        return block if rewritten_json.nil? || rewritten_json.empty? || rewritten_json == raw_json

        new_input = JSON.parse(rewritten_json)
        new_input == input ? block : block.merge("input" => new_input)
      rescue JSON::ParserError
        block
      end

      def whole_json_document?(text)
        stripped = text.strip
        return false unless (stripped.start_with?("{") && stripped.end_with?("}")) ||
                            (stripped.start_with?("[") && stripped.end_with?("]"))

        parsed = JSON.parse(stripped)
        parsed.is_a?(Hash) || parsed.is_a?(Array)
      rescue JSON::ParserError
        false
      end
    end
  end
end
