# frozen_string_literal: true

require "json"
require_relative "parser"

module Ljack
  module Sse
    # Rewrites Anthropic Messages API SSE streams in real time.
    #
    # - Only intercepts `content_block_delta` with `delta.type == "text_delta"`
    #   inside a content block whose `type == "text"`.
    # - `tool_use`, `thinking`, `input_json_delta`, etc. pass through untouched.
    # - Buffers text until a sentence delimiter (`。`, `！`, `？`, `\n`) or max_buffer_chars.
    # - Detects Markdown fenced code blocks (```) via a line-start state machine
    #   and streams code block contents verbatim without rewriting.
    class StreamRewriter
      FENCE_MARKER = "```"

      def initialize(transformer:, delimiters: /[。！？\n]/, max_buffer_chars: 400)
        @transformer = transformer
        @delimiters = delimiters
        @max_buffer_chars = max_buffer_chars
        @parser = Parser.new

        # Per-block tracking: index => block_type ("text", "tool_use", "thinking", ...)
        @block_types = {}
        @active_text_index = nil

        # Text buffering & code fence state
        @buffer = +""
        @in_code_fence = false
        @at_line_start = true
        @pending_ticks = +""
      end

      # Feed raw HTTP chunk bytes; returns rewritten SSE string chunks to emit downstream.
      def feed(chunk)
        output = +""
        @parser.feed(chunk).each do |event|
          output << handle_event(event)
        end
        output
      end

      # Flush any remaining buffered text/events when the upstream stream closes.
      def finish
        output = +""
        @parser.flush.each do |event|
          output << handle_event(event)
        end
        output << flush_text_buffer!
        output
      end

      private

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
          flushed = flush_text_buffer!
          flushed + event.raw
        else
          event.raw
        end
      end

      def handle_block_start(event, payload)
        index = payload["index"]
        block_type = payload.dig("content_block", "type")
        @block_types[index] = block_type

        if block_type == "text"
          @active_text_index = index
          initial_text = payload.dig("content_block", "text")
          if initial_text && !initial_text.empty?
            # Keep block start empty and push initial text through our state machine
            modified = payload.dup
            modified["content_block"] = payload["content_block"].merge("text" => "")
            start_sse = build_sse_event("content_block_start", modified)
            start_sse + process_text_delta(index, initial_text)
          else
            event.raw
          end
        else
          event.raw
        end
      end

      def handle_block_delta(event, payload)
        index = payload["index"]
        delta = payload["delta"]

        unless @block_types[index] == "text" && delta.is_a?(Hash) && delta["type"] == "text_delta"
          return event.raw
        end

        @active_text_index = index
        text = delta["text"].to_s
        return "" if text.empty?

        process_text_delta(index, text)
      end

      def handle_block_stop(event, payload)
        index = payload["index"]
        output = +""
        if @block_types[index] == "text"
          output << flush_text_buffer!(index)
          reset_text_state!
        end
        @block_types.delete(index)
        output << event.raw
        output
      end

      def process_text_delta(index, text)
        output = +""
        fence_chunk = +""

        text.each_char do |ch|
          if @in_code_fence
            emitted = process_char_in_fence(ch)
            fence_chunk << emitted unless emitted.empty?
            unless @in_code_fence
              # Just exited fence: emit accumulated code chunk immediately
              output << emit_text_delta(index, fence_chunk) unless fence_chunk.empty?
              fence_chunk.clear
            end
          else
            output << process_char_outside_fence(index, ch)
          end
        end

        output << emit_text_delta(index, fence_chunk) unless fence_chunk.empty?
        output
      end

      def process_char_outside_fence(index, ch)
        output = +""

        # Track potential ``` fence opener at the start of a line
        if @at_line_start && ch == "`"
          @pending_ticks << ch
          if @pending_ticks == FENCE_MARKER
            # Entering a fenced code block: flush prose buffer first, then emit fence verbatim
            output << flush_prose_buffer!(index)
            @in_code_fence = true
            @at_line_start = false
            output << emit_text_delta(index, @pending_ticks)
            @pending_ticks.clear
          end
          return output
        end

        unless @pending_ticks.empty?
          @buffer << @pending_ticks
          @pending_ticks.clear
        end

        @buffer << ch
        @at_line_start = (ch == "\n")

        if ch.match?(@delimiters) || @buffer.length >= @max_buffer_chars
          output << flush_prose_buffer!(index)
        end

        output
      end

      def process_char_in_fence(ch)
        if @at_line_start && ch == "`"
          @pending_ticks << ch
          if @pending_ticks == FENCE_MARKER
            @in_code_fence = false
            @at_line_start = false
            emitted = @pending_ticks.dup
            @pending_ticks.clear
            return emitted
          end
          return ""
        end

        out = +""
        unless @pending_ticks.empty?
          out << @pending_ticks
          @pending_ticks.clear
        end
        out << ch
        @at_line_start = (ch == "\n")
        out
      end

      def flush_text_buffer!(index = @active_text_index)
        return "" if index.nil?

        output = +""
        unless @pending_ticks.empty?
          if @in_code_fence
            output << emit_text_delta(index, @pending_ticks)
          else
            @buffer << @pending_ticks
          end
          @pending_ticks.clear
        end

        output << flush_prose_buffer!(index) unless @buffer.empty?
        output
      end

      def flush_prose_buffer!(index)
        return "" if @buffer.empty?

        segment = @buffer.dup
        @buffer.clear

        rewritten = transform_segment(segment)
        return "" if rewritten.nil? || rewritten.empty?

        emit_text_delta(index, rewritten)
      end

      def transform_segment(segment)
        # Preserve pure whitespace/newlines without invoking the transformer
        return segment if segment.strip.empty?

        # Split trailing newline(s) so models don't drop formatting line breaks
        if segment =~ /\A(.*?)(\r?\n+)\z/m
          body = Regexp.last_match(1)
          trailing = Regexp.last_match(2)
          return segment if body.strip.empty?

          transformed = @transformer.call(body)
          "#{transformed}#{trailing}"
        else
          @transformer.call(segment)
        end
      end

      def emit_text_delta(index, text)
        return "" if text.empty?

        payload = {
          "type" => "content_block_delta",
          "index" => index,
          "delta" => {
            "type" => "text_delta",
            "text" => text
          }
        }
        build_sse_event("content_block_delta", payload)
      end

      def build_sse_event(event_name, payload)
        "event: #{event_name}\ndata: #{JSON.generate(payload)}\n\n"
      end

      def parse_json(str)
        JSON.parse(str)
      rescue JSON::ParserError
        nil
      end

      def reset_text_state!
        @buffer.clear
        @pending_ticks.clear
        @in_code_fence = false
        @at_line_start = true
        @active_text_index = nil
      end
    end
  end
end
