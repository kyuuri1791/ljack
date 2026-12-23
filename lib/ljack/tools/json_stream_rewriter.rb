# frozen_string_literal: true

require "json"
require_relative "../markdown/stream_rewriter"

module Ljack
  module Tools
    # Incremental RFC 8259 JSON lexer/rewriter for `tool_use` `input_json_delta` chunks.
    #
    # - Emits non-target JSON structure, keys, numbers, booleans, and excluded string fields
    #   byte-for-byte untouched.
    # - For eligible prose/Markdown string fields (e.g. esa MCP `body_md`, `message`,
    #   `AskUserQuestion`, `ExitPlanMode`), decodes incoming JSON escapes on the fly,
    #   streams the text through `Markdown::StreamRewriter` sentence-by-sentence, and
    #   re-encodes rewritten chunks back into valid JSON string content immediately.
    class JsonStreamRewriter
      MAX_CAPTURED_SCALAR_CHARS = 1024
      SINGLE_LINE_IDENTIFIER_LIKE_RE = %r{\A(?:https?://|mailto:|/|~/|\.\.?/|[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-/]*\z)}

      attr_reader :observed_scalars

      def initialize(field_strategy:, markdown_rewriter_factory:)
        @field_strategy = field_strategy
        @markdown_rewriter_factory = markdown_rewriter_factory

        @stack = []
        @lexer_state = :outside
        @in_primitive = false

        @string_role = nil
        @escape_state = :none
        @unicode_hex = +""
        @pending_high_surrogate = nil
        @decoded_buf = +""
        @capture_scalar_key = nil
        @active_md_rewriter = nil
        @observed_scalars = {}
      end

      def feed(json_chunk)
        return "" if json_chunk.nil? || json_chunk.empty?

        output = +""
        json_chunk.each_char do |ch|
          if @lexer_state == :outside
            process_outside_char(ch, output)
          else
            process_string_char(ch, output)
          end
        end
        output
      end

      def finish
        output = +""
        if @lexer_state == :in_string && @string_role == :rewrite_markdown && @active_md_rewriter
          flush_pending_surrogate!(output)
          tail = @active_md_rewriter.finish
          output << encode_json_inner(tail) unless tail.empty?
          @active_md_rewriter = nil
        elsif @lexer_state == :in_string && @string_role == :rewrite_slash_title
          flush_pending_surrogate!(output)
          rewritten = rewrite_slash_prefixed_title(@decoded_buf)
          output << encode_json_inner(rewritten) unless rewritten.empty?
          @decoded_buf.clear
        end
        output
      end

      private

      def process_outside_char(ch, output)
        if @in_primitive
          if ch == " " || ch == "\t" || ch == "\n" || ch == "\r" || ch == "," || ch == "}" || ch == "]"
            @in_primitive = false
            mark_value_completed!
          else
            output << ch
            return
          end
        end

        case ch
        when " ", "\t", "\n", "\r"
          output << ch
        when "{"
          mark_value_started!
          @stack << { type: :object, state: :key_or_end, current_key: nil }
          output << ch
        when "}"
          @stack.pop if @stack.last && @stack.last[:type] == :object
          mark_value_completed!
          output << ch
        when "["
          mark_value_started!
          @stack << { type: :array, state: :value_or_end, index: 0 }
          output << ch
        when "]"
          @stack.pop if @stack.last && @stack.last[:type] == :array
          mark_value_completed!
          output << ch
        when ":"
          @stack.last[:state] = :value if @stack.last && @stack.last[:type] == :object
          output << ch
        when ","
          top = @stack.last
          if top
            if top[:type] == :object
              top[:state] = :key
              top[:current_key] = nil
            elsif top[:type] == :array
              top[:state] = :value
              top[:index] += 1
            end
          end
          output << ch
        when '"'
          enter_string!(output)
        else
          mark_value_started!
          @in_primitive = true
          output << ch
        end
      end

      def enter_string!(output)
        top = @stack.last
        is_key = top && top[:type] == :object && (top[:state] == :key || top[:state] == :key_or_end)

        @lexer_state = :in_string
        @escape_state = :none
        @unicode_hex.clear
        @pending_high_surrogate = nil
        @decoded_buf.clear
        @capture_scalar_key = nil

        output << '"'

        if is_key
          @string_role = :key
          return
        end

        mark_value_started!
        path = current_path
        strategy = @field_strategy.call(path, @observed_scalars)

        case strategy
        when :markdown
          @string_role = :rewrite_markdown
          @active_md_rewriter = @markdown_rewriter_factory.call
        when :slash_prefixed_title
          @string_role = :rewrite_slash_title
        else
          @string_role = :passthrough
          if path.length == 1 && path[0].is_a?(String)
            @capture_scalar_key = path[0]
          end
        end
      end

      def process_string_char(ch, output)
        # Fast verbatim path for non-rewritten string values that don't need scalar capture
        if @string_role == :passthrough && @capture_scalar_key.nil?
          if @escape_state == :backslash
            @escape_state = :none
            output << ch
          elsif ch == "\\"
            @escape_state = :backslash
            output << ch
          elsif ch == '"'
            @lexer_state = :outside
            mark_value_completed!
            output << '"'
          else
            output << ch
          end
          return
        end

        # For keys and scalar-captured passthrough values, emit raw JSON chars immediately
        # while decoding in parallel so object keys and `file_path` are tracked accurately.
        emit_raw = (@string_role == :key || @string_role == :passthrough)

        if @escape_state == :none
          if ch == "\\"
            output << ch if emit_raw
            @escape_state = :backslash
          elsif ch == '"'
            flush_pending_surrogate!(output)
            finish_current_string!(output, emit_raw: emit_raw)
          else
            output << ch if emit_raw
            flush_pending_surrogate!(output)
            deliver_decoded_char(ch, output)
          end
        elsif @escape_state == :backslash
          output << ch if emit_raw
          case ch
          when "u"
            @escape_state = :unicode
            @unicode_hex.clear
          when '"', "\\", "/"
            @escape_state = :none
            flush_pending_surrogate!(output)
            deliver_decoded_char(ch, output)
          when "b"
            @escape_state = :none
            flush_pending_surrogate!(output)
            deliver_decoded_char("\b", output)
          when "f"
            @escape_state = :none
            flush_pending_surrogate!(output)
            deliver_decoded_char("\f", output)
          when "n"
            @escape_state = :none
            flush_pending_surrogate!(output)
            deliver_decoded_char("\n", output)
          when "r"
            @escape_state = :none
            flush_pending_surrogate!(output)
            deliver_decoded_char("\r", output)
          when "t"
            @escape_state = :none
            flush_pending_surrogate!(output)
            deliver_decoded_char("\t", output)
          else
            @escape_state = :none
            flush_pending_surrogate!(output)
            deliver_decoded_char(ch, output)
          end
        elsif @escape_state == :unicode
          output << ch if emit_raw
          @unicode_hex << ch
          if @unicode_hex.length == 4
            codepoint = @unicode_hex.to_i(16)
            @escape_state = :none
            handle_decoded_codepoint(codepoint, output)
          end
        end
      end

      def handle_decoded_codepoint(cp, output)
        if cp >= 0xD800 && cp <= 0xDBFF
          flush_pending_surrogate!(output)
          @pending_high_surrogate = cp
        elsif cp >= 0xDC00 && cp <= 0xDFFF
          if @pending_high_surrogate
            combined = 0x10000 + ((@pending_high_surrogate - 0xD800) << 10) + (cp - 0xDC00)
            @pending_high_surrogate = nil
            deliver_decoded_char(combined.chr(Encoding::UTF_8), output)
          else
            deliver_decoded_char("\uFFFD", output)
          end
        else
          flush_pending_surrogate!(output)
          deliver_decoded_char(cp.chr(Encoding::UTF_8), output)
        end
      end

      def flush_pending_surrogate!(output)
        return unless @pending_high_surrogate

        @pending_high_surrogate = nil
        deliver_decoded_char("\uFFFD", output)
      end

      def deliver_decoded_char(decoded_str, output)
        case @string_role
        when :key
          @decoded_buf << decoded_str
        when :passthrough
          if @capture_scalar_key && @decoded_buf.length < MAX_CAPTURED_SCALAR_CHARS
            @decoded_buf << decoded_str
          end
        when :rewrite_slash_title
          @decoded_buf << decoded_str
        when :rewrite_markdown
          emitted = @active_md_rewriter.feed(decoded_str)
          output << encode_json_inner(emitted) unless emitted.empty?
        end
      end

      def finish_current_string!(output, emit_raw:)
        case @string_role
        when :key
          output << '"' if emit_raw
          top = @stack.last
          if top && top[:type] == :object
            top[:current_key] = @decoded_buf.dup
            top[:state] = :colon
          end
        when :passthrough
          output << '"' if emit_raw
          @observed_scalars[@capture_scalar_key] = @decoded_buf.dup if @capture_scalar_key
          mark_value_completed!
        when :rewrite_slash_title
          rewritten = rewrite_slash_prefixed_title(@decoded_buf)
          output << encode_json_inner(rewritten) unless rewritten.empty?
          output << '"'
          mark_value_completed!
        when :rewrite_markdown
          tail = @active_md_rewriter.finish
          output << encode_json_inner(tail) unless tail.empty?
          @active_md_rewriter = nil
          output << '"'
          mark_value_completed!
        end

        @decoded_buf.clear
        @capture_scalar_key = nil
        @string_role = nil
        @lexer_state = :outside
      end

      def rewrite_slash_prefixed_title(raw)
        return raw if raw.empty? || raw.match?(SINGLE_LINE_IDENTIFIER_LIKE_RE)

        if !raw.include?("\n") && raw.include?("/")
          slash_idx = raw.rindex("/")
          prefix = raw[0..slash_idx]
          basename = raw[(slash_idx + 1)..]
          return raw if basename.nil? || basename.strip.empty?

          rewriter = @markdown_rewriter_factory.call
          rewritten_base = rewriter.feed(basename) + rewriter.finish
          "#{prefix}#{rewritten_base}"
        else
          rewriter = @markdown_rewriter_factory.call
          rewriter.feed(raw) + rewriter.finish
        end
      end

      def encode_json_inner(str)
        JSON.generate(str)[1...-1]
      end

      def current_path
        @stack.filter_map do |frame|
          if frame[:type] == :object
            frame[:current_key]
          elsif frame[:type] == :array
            frame[:index]
          end
        end
      end

      def mark_value_started!
        top = @stack.last
        return unless top

        if top[:type] == :object && top[:state] == :value
          top[:state] = :in_value
        elsif top[:type] == :array && (top[:state] == :value || top[:state] == :value_or_end)
          top[:state] = :in_value
        end
      end

      def mark_value_completed!
        top = @stack.last
        return unless top

        top[:state] = :comma_or_end if top[:state] == :in_value || top[:state] == :value || top[:state] == :value_or_end
      end
    end
  end
end
