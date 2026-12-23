# frozen_string_literal: true

require "json"
require_relative "parser"
require_relative "../markdown/stream_rewriter"
require_relative "../tools/policy"
require_relative "../tools/json_stream_rewriter"
require_relative "../tools/buffered_rewriter"

module Ljack
  module Sse
    # Rewrites Anthropic Messages API SSE streams in real time:
    #
    # - `text` content blocks (`text_delta`): streamed through `Markdown::StreamRewriter`
    #   (sentence/table buffering, CommonMark code-fence preservation, 2-sentence context).
    # - `tool_use` content blocks (`input_json_delta`): routed via `Tools::Policy` so
    #   MCP prose/Markdown fields (esa `body_md`, Slack, Notion, etc.), `AskUserQuestion`,
    #   `ExitPlanMode`, `.md` `Write`/`Edit`, and `gh pr/issue/release` / `git commit` bodies
    #   are naturalized while code files, `Edit.old_string`, identifiers, and search queries
    #   pass through untouched.
    # - `thinking` / `redacted_thinking` blocks (cryptographically signed by Anthropic) pass
    #   through byte-for-byte untouched.
    class StreamRewriter
      def initialize(transformer:, delimiters: /[。！？\n]/, max_buffer_chars: 400, context_sentences: 2, tool_policy: nil)
        @transformer = transformer
        @delimiters = delimiters
        @max_buffer_chars = max_buffer_chars
        @context_sentences = context_sentences.to_i
        @tool_policy = tool_policy || Tools::Policy.new(enabled: true)
        @parser = Parser.new

        # Per-block state: index => { type: "text"|"tool_use"|..., handler: ... }
        @blocks = {}
      end

      # Feed raw HTTP chunk bytes; returns rewritten SSE string chunks to emit downstream.
      def feed(chunk)
        output = +""
        @parser.feed(chunk).each do |event|
          output << handle_event(event)
        end
        output
      end

      # Flush any remaining buffered text/tool events when the upstream stream closes.
      def finish
        output = +""
        @parser.flush.each do |event|
          output << handle_event(event)
        end
        output << flush_all_open_blocks!
        output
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

      def handle_event(event)
        return event.raw if event.data.nil? || event.data.empty? || event.data == "[DONE]"

        payload = parse_json(event.data)
        return event.raw unless payload.is_a?(Hash)

        type = payload["type"] || event.event

        case type
        when "content_block_start"
          handle_block_start(event, payload)
        when "content_block_delta"
          handle_block_delta(event, payload)
        when "content_block_stop"
          handle_block_stop(event, payload)
        when "message_delta", "message_stop"
          flush_all_open_blocks! + event.raw
        else
          event.raw
        end
      end

      def handle_block_start(event, payload)
        index = payload["index"]
        content_block = payload["content_block"]
        block_type = content_block.is_a?(Hash) ? content_block["type"] : nil

        case block_type
        when "text"
          md_rewriter = build_markdown_rewriter
          @blocks[index] = { type: :text, rewriter: md_rewriter }

          initial_text = content_block["text"]
          if initial_text && !initial_text.empty?
            modified = payload.merge("content_block" => content_block.merge("text" => ""))
            emitted = md_rewriter.feed(initial_text)
            build_sse_event("content_block_start", modified) + emit_text_delta(index, emitted)
          else
            event.raw
          end
        when "tool_use"
          tool_name = content_block["name"].to_s
          @blocks[index] = build_tool_block_state(tool_name)
          event.raw
        else
          @blocks[index] = { type: :passthrough }
          event.raw
        end
      end

      def build_tool_block_state(tool_name)
        mode = @tool_policy.mode_for_tool(tool_name)
        md_factory = ->(initial_fence: nil) { build_markdown_rewriter(initial_fence: initial_fence) }

        case mode
        when :stream_json
          rewriter = Tools::JsonStreamRewriter.new(
            field_strategy: ->(path, obs) { @tool_policy.field_strategy(tool_name, path, obs) },
            markdown_rewriter_factory: -> { md_factory.call }
          )
          { type: :tool_stream, rewriter: rewriter }
        when :buffered_write, :buffered_edit, :buffered_bash
          rewriter = Tools::BufferedRewriter.new(
            mode: mode,
            markdown_rewriter_factory: md_factory
          )
          { type: :tool_buffered, rewriter: rewriter }
        else
          { type: :passthrough }
        end
      end

      def handle_block_delta(event, payload)
        index = payload["index"]
        delta = payload["delta"]
        state = @blocks[index]
        return event.raw unless state && delta.is_a?(Hash)

        case state[:type]
        when :text
          return event.raw unless delta["type"] == "text_delta"

          text = delta["text"].to_s
          return "" if text.empty?

          emitted = state[:rewriter].feed(text)
          emit_text_delta(index, emitted)
        when :tool_stream
          return event.raw unless delta["type"] == "input_json_delta"

          partial = delta["partial_json"].to_s
          return "" if partial.empty?

          emitted = state[:rewriter].feed(partial)
          emit_input_json_delta(index, emitted)
        when :tool_buffered
          return event.raw unless delta["type"] == "input_json_delta"

          partial = delta["partial_json"].to_s
          return "" if partial.empty?

          emitted = state[:rewriter].feed(partial)
          emitted ? emit_input_json_delta(index, emitted) : ""
        else
          event.raw
        end
      end

      def handle_block_stop(event, payload)
        index = payload["index"]
        output = flush_block!(index)
        output << event.raw
        output
      end

      def flush_block!(index)
        state = @blocks.delete(index)
        return +"" unless state

        output = +""
        case state[:type]
        when :text
          tail = state[:rewriter].finish
          output << emit_text_delta(index, tail) unless tail.empty?
        when :tool_stream
          tail = state[:rewriter].finish
          output << emit_input_json_delta(index, tail) unless tail.empty?
        when :tool_buffered
          tail = state[:rewriter].finish
          output << emit_input_json_delta(index, tail) if tail && !tail.empty?
        end
        output
      end

      def flush_all_open_blocks!
        output = +""
        @blocks.keys.sort.each do |idx|
          output << flush_block!(idx)
        end
        output
      end

      def emit_text_delta(index, text)
        return "" if text.nil? || text.empty?

        build_sse_event(
          "content_block_delta",
          {
            "type" => "content_block_delta",
            "index" => index,
            "delta" => { "type" => "text_delta", "text" => text }
          }
        )
      end

      def emit_input_json_delta(index, partial_json)
        return "" if partial_json.nil? || partial_json.empty?

        build_sse_event(
          "content_block_delta",
          {
            "type" => "content_block_delta",
            "index" => index,
            "delta" => { "type" => "input_json_delta", "partial_json" => partial_json }
          }
        )
      end

      def build_sse_event(event_name, payload)
        "event: #{event_name}\ndata: #{JSON.generate(payload)}\n\n"
      end

      def parse_json(str)
        JSON.parse(str)
      rescue JSON::ParserError
        nil
      end
    end
  end
end
