# frozen_string_literal: true

module Ljack
  module Markdown
    # Pure text-stream Markdown naturalizer independent of SSE transport.
    #
    # - Buffers prose until a sentence delimiter (`。`, `！`, `？`, `\n`) or max_buffer_chars.
    # - Buffers Markdown table rows until `\n` so periods inside cells never split a row.
    # - Detects CommonMark fenced code blocks (indented fences, `~~~`, 3+ backticks/tildes,
    #   nested fences where closing requires same char and >= opening length) and streams
    #   code block contents verbatim without rewriting.
    # - Supports `initial_fence: { char: "`", len: 3 }` for partial `Edit` patches that
    #   begin inside an already-open code fence in an existing Markdown file.
    class StreamRewriter
      MAX_CONTEXT_CHARS = 180
      MAX_TABLE_ROW_CHARS = 4096
      OPEN_FENCE_LINE_RE = /\A[ \t]*(`{3,}|~{3,})([^\r\n]*)\r?\z/

      def self.rewrite(text, transformer:, delimiters: /[。！？\n]/, max_buffer_chars: 400, context_sentences: 2, initial_fence: nil)
        return text if text.nil? || text.empty?

        rewriter = new(
          transformer: transformer,
          delimiters: delimiters,
          max_buffer_chars: max_buffer_chars,
          context_sentences: context_sentences,
          initial_fence: initial_fence
        )
        rewriter.feed(text) + rewriter.finish
      end

      # Determines whether `target_substring` inside `full_markdown` begins inside an
      # unclosed CommonMark fenced code block. Returns `{ char: "`"|"~", len: Integer }`
      # when inside a code fence, or `nil` when in normal Markdown prose.
      def self.fence_state_at(full_markdown, target_substring)
        return nil if full_markdown.nil? || target_substring.nil? || target_substring.empty?

        offset = full_markdown.index(target_substring)
        return nil unless offset

        prefix = full_markdown[0...offset]
        # Only complete lines preceding `offset` can open or close a CommonMark fence
        last_nl = prefix.rindex("\n")
        return nil unless last_nl

        in_fence = false
        fence_char = nil
        fence_len = 0

        prefix[0..last_nl].each_line do |raw_line|
          line = raw_line.chomp("\n").chomp("\r")
          if !in_fence
            next unless (m = line.match(OPEN_FENCE_LINE_RE))

            ticks = m[1]
            info = m[2]
            next if ticks[0] == "`" && info.include?("`")

            in_fence = true
            fence_char = ticks[0]
            fence_len = ticks.length
          elsif line.match?(/\A[ \t]*#{Regexp.escape(fence_char)}{#{fence_len},}[ \t]*\z/)
            in_fence = false
            fence_char = nil
            fence_len = 0
          end
        end

        in_fence ? { char: fence_char, len: fence_len } : nil
      end

      def initialize(transformer:, delimiters: /[。！？\n]/, max_buffer_chars: 400, context_sentences: 2, initial_fence: nil)
        @transformer = transformer
        @delimiters = delimiters
        @max_buffer_chars = max_buffer_chars
        @context_sentences = context_sentences.to_i
        @accepts_context = transformer_accepts_context?(transformer)

        reset!(initial_fence: initial_fence)
      end

      def reset!(initial_fence: nil)
        @buffer = +""
        @line_phase = :indent
        @pending_indent = +""
        @pending_fence_chars = +""
        @pending_info = +""

        @close_phase = :indent
        @close_buf = +""
        @close_count = 0
        @recent_sentences = []
        @consecutive_newlines = 0

        if initial_fence && initial_fence[:char] && initial_fence[:len].to_i >= 3
          @in_code_fence = true
          @fence_char = initial_fence[:char]
          @fence_len = initial_fence[:len].to_i
        else
          @in_code_fence = false
          @fence_char = nil
          @fence_len = 0
        end
      end

      def feed(text)
        return "" if text.nil? || text.empty?

        output = +""
        text.each_char do |ch|
          if @in_code_fence
            output << process_char_in_fence(ch)
          else
            output << process_char_outside_fence(ch)
          end
        end
        output
      end

      def finish
        output = +""

        if @in_code_fence
          unless @close_buf.empty?
            output << @close_buf
            @close_buf.clear
          end
          return output
        end

        # Flush any incomplete opening-fence candidate
        if !@pending_indent.empty? || !@pending_fence_chars.empty? || !@pending_info.empty?
          if @pending_fence_chars.length >= 3 && !(@pending_fence_chars[0] == "`" && @pending_info.include?("`"))
            output << enter_code_fence!("")
          else
            @buffer << @pending_indent << @pending_fence_chars << @pending_info
            clear_pending_fence!
          end
        end

        output << flush_prose_buffer! unless @buffer.empty?
        output
      end

      private

      def process_char_outside_fence(ch)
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
            output << flush_prose_buffer!
            @buffer << @pending_indent << ch
            @pending_indent.clear
            @consecutive_newlines = 0
            @line_phase = :table_row
            return output
          else
            @buffer << @pending_indent
            @pending_indent.clear
            @line_phase = :body
            return append_prose_char(ch)
          end
        end

        # State 1b: Inside a Markdown table row (buffer until newline so periods inside cells don't split the row)
        if @line_phase == :table_row
          @buffer << ch
          if ch == "\n"
            @consecutive_newlines = 1
            @line_phase = :indent
            return flush_prose_buffer!
          elsif @buffer.length >= MAX_TABLE_ROW_CHARS
            return flush_prose_buffer!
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
              return enter_code_fence!("\n")
            else
              @pending_info << ch
              @line_phase = :fence_info
              return output
            end
          else
            @buffer << @pending_indent << @pending_fence_chars
            @pending_indent.clear
            @pending_fence_chars.clear
            @line_phase = :body
            return append_prose_char(ch)
          end
        end

        # State 3: Buffering info string of a candidate opening fence until \n
        if @line_phase == :fence_info
          if ch == "\n"
            if @pending_fence_chars[0] == "`" && @pending_info.include?("`")
              raw_line = "#{@pending_indent}#{@pending_fence_chars}#{@pending_info}\n"
              clear_pending_fence!
              @line_phase = :indent
              @buffer << raw_line
              return flush_prose_buffer!
            else
              return enter_code_fence!("\n")
            end
          else
            @pending_info << ch
            return output
          end
        end

        # State 4: Normal prose body
        append_prose_char(ch)
      end

      def enter_code_fence!(trailing)
        output = +""
        output << flush_prose_buffer!

        fence_line = "#{@pending_indent}#{@pending_fence_chars}#{@pending_info}#{trailing}"
        @fence_char = @pending_fence_chars[0]
        @fence_len = @pending_fence_chars.length
        clear_pending_fence!

        @in_code_fence = true
        @close_phase = :indent
        @close_buf = +""
        @close_count = 0

        output << fence_line
        output
      end

      def append_prose_char(ch)
        @buffer << ch
        if ch == "\n"
          @consecutive_newlines += 1
          @recent_sentences.clear if @consecutive_newlines >= 2
          @line_phase = :indent
          return flush_prose_buffer!
        elsif ch != "\r" && ch != " " && ch != "\t"
          @consecutive_newlines = 0
        end

        if unclosed_pipe_table_line?(@buffer)
          return @buffer.length >= MAX_TABLE_ROW_CHARS ? flush_prose_buffer! : ""
        end

        if @buffer.length >= @max_buffer_chars
          flush_prose_buffer!
        elsif ch.match?(@delimiters) && !inside_inline_span?(@buffer)
          flush_prose_buffer!
        else
          ""
        end
      end

      def inside_inline_span?(buf)
        in_ticks = 0
        single_quote_depth = 0
        double_quote_depth = 0
        i = 0
        n = buf.length

        while i < n
          ch = buf[i]
          if ch == "`"
            run = 1
            run += 1 while (i + run) < n && buf[i + run] == "`"
            if in_ticks == 0
              in_ticks = run
            elsif run == in_ticks
              in_ticks = 0
            end
            i += run
            next
          elsif in_ticks == 0
            case ch
            when "「"
              single_quote_depth += 1
            when "」"
              single_quote_depth -= 1 if single_quote_depth > 0
            when "『"
              double_quote_depth += 1
            when "』"
              double_quote_depth -= 1 if double_quote_depth > 0
            end
          end
          i += 1
        end

        in_ticks > 0 || single_quote_depth > 0 || double_quote_depth > 0
      end

      def unclosed_pipe_table_line?(buf)
        return false unless buf.include?("|")

        stripped = buf.gsub(/`+[^`]*`+/, "").gsub('\\|', "")
        stripped.include?("|")
      end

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

      def flush_prose_buffer!
        return "" if @buffer.empty?

        segment = @buffer.dup
        @buffer.clear

        rewritten = transform_segment(segment)
        rewritten.nil? ? "" : rewritten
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

      def clear_pending_fence!
        @pending_indent.clear
        @pending_fence_chars.clear
        @pending_info.clear
      end
    end
  end
end
