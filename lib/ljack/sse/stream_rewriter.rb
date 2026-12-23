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
    # - Detects CommonMark fenced code blocks (indented fences, `~~~`, 3+ backticks/tildes,
    #   nested fences where closing requires same char and >= opening length) and streams
    #   code block contents verbatim without rewriting.
    class StreamRewriter
      MAX_CONTEXT_CHARS = 180
      MAX_TABLE_ROW_CHARS = 4096

      def initialize(transformer:, delimiters: /[。！？\n]/, max_buffer_chars: 400, context_sentences: 2)
        @transformer = transformer
        @delimiters = delimiters
        @max_buffer_chars = max_buffer_chars
        @context_sentences = context_sentences.to_i
        @accepts_context = transformer_accepts_context?(transformer)
        @parser = Parser.new

        # Per-block tracking: index => block_type ("text", "tool_use", "thinking", ...)
        @block_types = {}
        @active_text_index = nil

        reset_text_state!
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

      # Outside a code fence, detect CommonMark opening fences:
      #   [ \t]* (`{3,} | ~{3,}) info_string \n
      # (For backtick fences, CommonMark forbids backticks in info_string so inline
      #  code like ```foo``` on one line is NOT misclassified as a fence.)
      def process_char_outside_fence(index, ch)
        output = +""

        # State 1: Collecting optional leading whitespace at line start
        if @line_phase == :indent
          if ch == " " || ch == "\t"
            @pending_indent << ch
            return output
          elsif ch == "`" || ch == "~"
            @pending_fence_chars << ch
            @line_phase = :fence_chars
            return output
          elsif ch == "|"
            # Markdown table row: flush preceding prose, then buffer full row until newline
            output << flush_prose_buffer!(index)
            @buffer << @pending_indent << ch
            @pending_indent.clear
            @consecutive_newlines = 0
            @line_phase = :table_row
            return output
          else
            # Normal prose line start
            @buffer << @pending_indent
            @pending_indent.clear
            @line_phase = :body
            return append_prose_char(index, ch)
          end
        end

        # State 1b: Inside a Markdown table row (buffer until newline so periods inside cells don't split the row)
        if @line_phase == :table_row
          @buffer << ch
          if ch == "\n"
            @consecutive_newlines = 1
            @line_phase = :indent
            return flush_prose_buffer!(index)
          elsif @buffer.length >= MAX_TABLE_ROW_CHARS
            return flush_prose_buffer!(index)
          else
            return ""
          end
        end

        # State 2: Collecting consecutive fence characters (` or ~)
        if @line_phase == :fence_chars
          if ch == @pending_fence_chars[0]
            @pending_fence_chars << ch
            return output
          elsif @pending_fence_chars.length >= 3
            if ch == "\n"
              # Immediate opening fence with empty info string
              return enter_code_fence!(index, "\n")
            else
              @pending_info << ch
              @line_phase = :fence_info
              return output
            end
          else
            # Fewer than 3 fence chars -> inline code or normal text
            @buffer << @pending_indent << @pending_fence_chars
            @pending_indent.clear
            @pending_fence_chars.clear
            @line_phase = :body
            return append_prose_char(index, ch)
          end
        end

        # State 3: Buffering info string of a candidate opening fence until \n
        if @line_phase == :fence_info
          if ch == "\n"
            if @pending_fence_chars[0] == "`" && @pending_info.include?("`")
              # CommonMark: backtick fence info string cannot contain backticks (inline code)
              raw_line = "#{@pending_indent}#{@pending_fence_chars}#{@pending_info}\n"
              clear_pending_fence!
              @line_phase = :indent
              @buffer << raw_line
              return flush_prose_buffer!(index)
            else
              return enter_code_fence!(index, "\n")
            end
          else
            @pending_info << ch
            return output
          end
        end

        # State 4: Normal prose body
        append_prose_char(index, ch)
      end

      def enter_code_fence!(index, trailing)
        output = +""
        output << flush_prose_buffer!(index)

        fence_line = "#{@pending_indent}#{@pending_fence_chars}#{@pending_info}#{trailing}"
        @fence_char = @pending_fence_chars[0]
        @fence_len = @pending_fence_chars.length
        clear_pending_fence!

        @in_code_fence = true
        @close_phase = :indent
        @close_buf = +""
        @close_count = 0

        output << emit_text_delta(index, fence_line)
        output
      end

      def append_prose_char(index, ch)
        @buffer << ch
        if ch == "\n"
          @consecutive_newlines += 1
          @recent_sentences.clear if @consecutive_newlines >= 2
          @line_phase = :indent
          return flush_prose_buffer!(index)
        elsif ch != "\r" && ch != " " && ch != "\t"
          @consecutive_newlines = 0
        end

        # If this line is a pipe-delimited GFM table row without a leading "|", wait for newline
        if unclosed_pipe_table_line?(@buffer)
          return @buffer.length >= MAX_TABLE_ROW_CHARS ? flush_prose_buffer!(index) : ""
        end

        if ch.match?(@delimiters) || @buffer.length >= @max_buffer_chars
          flush_prose_buffer!(index)
        else
          ""
        end
      end

      def unclosed_pipe_table_line?(buf)
        return false unless buf.include?("|")

        stripped = buf.gsub(/`+[^`]*`+/, "").gsub('\\|', "")
        stripped.include?("|")
      end

      # Inside a code fence, stream everything verbatim and detect CommonMark closing fence:
      #   [ \t]* <fence_char>{>= fence_len} [ \t]* \r? (\n | EOF)
      def process_char_in_fence(ch)
        case @close_phase
        when :indent
          if ch == " " || ch == "\t"
            @close_buf << ch
            ""
          elsif ch == @fence_char
            @close_buf << ch
            @close_count = 1
            @close_phase = :fence_chars
            ""
          else
            out = "#{@close_buf}#{ch}"
            @close_buf.clear
            @close_phase = (ch == "\n") ? :indent : :body
            out
          end
        when :fence_chars
          if ch == @fence_char
            @close_buf << ch
            @close_count += 1
            ""
          elsif @close_count >= @fence_len && (ch == " " || ch == "\t" || ch == "\r")
            @close_buf << ch
            @close_phase = :trailing_ws
            ""
          elsif @close_count >= @fence_len && ch == "\n"
            exit_code_fence!("\n")
          else
            out = "#{@close_buf}#{ch}"
            @close_buf.clear
            @close_count = 0
            @close_phase = (ch == "\n") ? :indent : :body
            out
          end
        when :trailing_ws
          if ch == " " || ch == "\t" || ch == "\r"
            @close_buf << ch
            ""
          elsif ch == "\n"
            exit_code_fence!("\n")
          else
            out = "#{@close_buf}#{ch}"
            @close_buf.clear
            @close_count = 0
            @close_phase = :body
            out
          end
        else # :body
          @close_phase = :indent if ch == "\n"
          ch
        end
      end

      def exit_code_fence!(trailing)
        emitted = "#{@close_buf}#{trailing}"
        @close_buf.clear
        @close_count = 0
        @in_code_fence = false
        @fence_char = nil
        @fence_len = 0
        @line_phase = :indent
        emitted
      end

      def flush_text_buffer!(index = @active_text_index)
        return "" if index.nil?

        output = +""

        if @in_code_fence
          unless @close_buf.empty?
            output << emit_text_delta(index, @close_buf)
            @close_buf.clear
          end
          return output
        end

        # Flush any incomplete opening-fence candidate
        if !@pending_indent.empty? || !@pending_fence_chars.empty? || !@pending_info.empty?
          if @pending_fence_chars.length >= 3 && !(@pending_fence_chars[0] == "`" && @pending_info.include?("`"))
            output << enter_code_fence!(index, "")
          else
            @buffer << @pending_indent << @pending_fence_chars << @pending_info
            clear_pending_fence!
          end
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
        return segment if segment.strip.empty?

        if segment =~ /\A(.*?)(\r?\n+)\z/m
          body = Regexp.last_match(1)
          trailing = Regexp.last_match(2)
          return segment if body.strip.empty?

          transformed = invoke_transformer(body)
          record_context_sentence(transformed)
          "#{transformed}#{trailing}"
        else
          transformed = invoke_transformer(segment)
          record_context_sentence(transformed)
          transformed
        end
      end

      def invoke_transformer(body)
        if @accepts_context && @context_sentences > 0 && !@recent_sentences.empty?
          @transformer.call(body, context: @recent_sentences.dup)
        else
          @transformer.call(body)
        end
      end

      def record_context_sentence(line)
        return if @context_sentences <= 0

        cleaned = line.to_s.strip
        return if cleaned.length < 4 || cleaned.length > 140
        return if cleaned.start_with?("|", "---", "***", "{", "[")
        return if cleaned.gsub(/`+[^`]*`+/, "").count("|") >= 2

        @recent_sentences << cleaned
        @recent_sentences.shift while @recent_sentences.length > @context_sentences
        while @recent_sentences.length > 1 && @recent_sentences.sum(&:length) > MAX_CONTEXT_CHARS
          @recent_sentences.shift
        end
      end

      def transformer_accepts_context?(callable)
        return false unless callable.respond_to?(:parameters)

        callable.parameters.any? { |type, name| type == :keyrest || ((type == :key || type == :keyreq) && name == :context) }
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

      def clear_pending_fence!
        @pending_indent.clear
        @pending_fence_chars.clear
        @pending_info.clear
      end

      def reset_text_state!
        @buffer = +""
        @in_code_fence = false
        @fence_char = nil
        @fence_len = 0

        @line_phase = :indent
        @pending_indent = +""
        @pending_fence_chars = +""
        @pending_info = +""

        @close_phase = :indent
        @close_buf = +""
        @close_count = 0
        @recent_sentences = []
        @consecutive_newlines = 0
        @active_text_index = nil
      end
    end
  end
end
