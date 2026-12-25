# frozen_string_literal: true

require "json"

module Ljack
  module Markdown
    # Separates and restores Markdown structural syntax (headings, list bullets, GFM task
    # checkboxes `- [ ] `, priority markers `★ `, colon topic labels, GFM table cells,
    # horizontal rules, and JSON payloads) so the rewriter and guards operate purely on prose.
    module Framing
      LineFrame = Struct.new(
        :prefix,
        :body,
        :suffix,
        :heading,
        :bullet,
        :has_topic_label,
        :skip,
        keyword_init: true
      )

      # Includes optional GFM task-list checkbox (`[ ]`, `[x]`, `[X]`) and leading priority symbol (`★`, `☆`, `※`)
      TASK_AND_MARKER_TAIL = /(?:\[[ xX]\][ \t]+)?(?:[★☆※][ \t]+)?/
      MARKDOWN_PREFIX_RE = /\A([ \t]*(?:\#{1,6}[ \t]+(?:(?:\d+\.|[\(（]\d+[\)）])[ \t]+)?|(?:[-*+]|\d+\.)[ \t]+#{TASK_AND_MARKER_TAIL}|>[ \t]+|[→⇒▶▸・][ \t]+)|[ \t]+)/.freeze
      HEADING_PREFIX_RE = /\A[ \t]*\#{1,6}[ \t]+/.freeze
      BULLET_PREFIX_RE = /\A[ \t]*(?:[-*+]|\d+\.|[→⇒▶▸・])[ \t]+/.freeze

      TOPIC_LABEL_RE = /\A(\*\*[^*\n、。，．！？!?]{1,35}:\*\*[ \t]+|[^:：\n、。，．！？!?]{1,35}(?:(?::[ \t]+)|(?:：[ \t]*)))/.freeze
      SENTENCE_PREDICATE_LABEL_RE = /(?:です|ます|でした|ました|ません|ください|でしょう)\z/.freeze
      COLON_LEADIN_RE = /[:：][ \t]*\z/.freeze

      HORIZONTAL_RULE_RE = /\A[ \t]*(?:[-*_][ \t]*){3,}\z/.freeze
      TABLE_SEPARATOR_RE = /\A[ \t]*\|?[ \t]*:?-{2,}:?[ \t]*(?:\|[ \t]*:?-{2,}:?[ \t]*)+\|?[ \t]*\z/.freeze
      TABLE_BR_SPLIT_RE = /(<br\s*\/?>)/i.freeze

      module_function

      def structural_skip?(text)
        stripped = text.strip
        stripped.match?(HORIZONTAL_RULE_RE) ||
          stripped.match?(TABLE_SEPARATOR_RE) ||
          json_payload_line?(stripped)
      end

      def table_row?(text)
        return false if text.include?("\n")

        stripped = text.strip
        return false if stripped.empty? || stripped.match?(TABLE_SEPARATOR_RE)

        unmasked = stripped.gsub(/`+[^`]*`+/, "").gsub('\\|', "")
        unmasked.start_with?("|") || unmasked.end_with?("|") || unmasked.count("|") >= 2
      end

      def extract_line_frame(text, min_heading_chars: 12, allow_topic_label: true)
        md_prefix = ""
        md_suffix = ""
        body = text

        if text =~ MARKDOWN_PREFIX_RE
          md_prefix = Regexp.last_match(1)
          body = text[md_prefix.length..]
          if body.strip.empty?
            return LineFrame.new(prefix: md_prefix, body: body, suffix: md_suffix, heading: false, bullet: false, has_topic_label: false, skip: true)
          end
        end

        is_heading = md_prefix.match?(HEADING_PREFIX_RE)
        is_bullet = md_prefix.match?(BULLET_PREFIX_RE)

        if is_heading && body.strip.length < min_heading_chars
          return LineFrame.new(prefix: md_prefix, body: body, suffix: md_suffix, heading: true, bullet: false, has_topic_label: false, skip: true)
        end

        if colon_leadin_line?(body)
          return LineFrame.new(prefix: md_prefix, body: body, suffix: md_suffix, heading: is_heading, bullet: is_bullet, has_topic_label: false, skip: true)
        end

        has_label = false
        if allow_topic_label
          label_prefix, rest_body = split_topic_label_prefix(body)
          if label_prefix
            md_prefix = "#{md_prefix}#{label_prefix}"
            body = rest_body
            has_label = true
            if body.strip.empty?
              return LineFrame.new(prefix: md_prefix, body: body, suffix: md_suffix, heading: is_heading, bullet: is_bullet, has_topic_label: true, skip: true)
            end
          end
        end

        # Unwrap whole-body bold framing (`**1. 見出し**`, `- **強調文。**`, `**太字見出し**`)
        if (bm = body.match(/\A([ \t]*\*\*(?:\d+\.[ \t]+)?)(.+?)(\*\*[ \t]*)\z/)) && !bm[2].include?("**")
          was_plain_line = md_prefix.strip.empty?
          md_prefix = "#{md_prefix}#{bm[1]}"
          body = bm[2]
          md_suffix = bm[3]
          if body.strip.empty? || colon_leadin_line?(body)
            return LineFrame.new(prefix: md_prefix, body: body, suffix: md_suffix, heading: is_heading, bullet: is_bullet, has_topic_label: has_label, skip: true)
          end
          if was_plain_line && !body.match?(/[。！？!?]/) &&
             (body.strip.length < min_heading_chars || !body.match?(/[ぁ-ん]/))
            return LineFrame.new(prefix: md_prefix, body: body, suffix: md_suffix, heading: true, bullet: false, has_topic_label: has_label, skip: true)
          end
        end

        LineFrame.new(
          prefix: md_prefix,
          body: body,
          suffix: md_suffix,
          heading: is_heading,
          bullet: is_bullet,
          has_topic_label: has_label,
          skip: false
        )
      end

      def rewrite_table_row(line, &rewrite_cell_sentence)
        positions = top_level_pipe_positions(line)
        return line if positions.empty?

        parts = []
        prev = 0
        positions.each do |pos|
          parts << line[prev...pos]
          prev = pos + 1
        end
        parts << line[prev..]

        first_idx = line[0...positions.first].strip.empty? ? 1 : 0
        last_idx = line[(positions.last + 1)..].strip.empty? ? (parts.length - 2) : (parts.length - 1)
        return line if first_idx > last_idx

        (first_idx..last_idx).each do |idx|
          parts[idx] = rewrite_table_cell(parts[idx], &rewrite_cell_sentence)
        end

        rebuilt = parts.join("|")
        top_level_pipe_positions(rebuilt).length == positions.length ? rebuilt : line
      end

      def rewrite_table_cell(raw_cell, &rewrite_cell_sentence)
        return raw_cell unless raw_cell =~ /\A([ \t]*)(.*?)([ \t]*)\z/m

        lead_ws = Regexp.last_match(1)
        content = Regexp.last_match(2)
        trail_ws = Regexp.last_match(3)
        return raw_cell if content.empty?

        rewritten = content.split(TABLE_BR_SPLIT_RE).map do |tok|
          if tok.match?(/\A#{TABLE_BR_SPLIT_RE}\z/)
            tok
          else
            rewrite_cell_sentences(tok, &rewrite_cell_sentence)
          end
        end.join
        return raw_cell unless top_level_pipe_positions(rewritten).empty?

        "#{lead_ws}#{rewritten}#{trail_ws}"
      end

      def rewrite_cell_sentences(cell_text, &rewrite_cell_sentence)
        pieces = split_cell_sentences(cell_text)
        return cell_text if pieces.empty?

        pieces.map do |piece|
          m = piece.match(/\A([ \t]*)(.*?)([ \t]*)\z/m)
          p_lead = m[1]
          p_core = m[2]
          p_trail = m[3]
          if p_core.empty?
            piece
          else
            rewritten_core = rewrite_cell_sentence.call(p_core)
            "#{p_lead}#{rewritten_core}#{p_trail}"
          end
        end.join
      end

      def split_cell_sentences(cell_text)
        pieces = []
        buf = +""
        in_ticks = 0
        sq_depth = 0
        dq_depth = 0
        paren_depth = 0
        i = 0
        n = cell_text.length

        while i < n
          ch = cell_text[i]
          if ch == "`"
            run = 1
            run += 1 while (i + run) < n && cell_text[i + run] == "`"
            buf << cell_text[i, run]
            if in_ticks == 0
              in_ticks = run
            elsif run == in_ticks
              in_ticks = 0
            end
            i += run
            next
          end

          buf << ch
          if in_ticks == 0
            case ch
            when "「" then sq_depth += 1
            when "」" then sq_depth -= 1 if sq_depth > 0
            when "『" then dq_depth += 1
            when "』" then dq_depth -= 1 if dq_depth > 0
            when "(", "（" then paren_depth += 1
            when ")", "）" then paren_depth -= 1 if paren_depth > 0
            when "。", "！", "？"
              if sq_depth == 0 && dq_depth == 0 && paren_depth == 0
                pieces << buf.dup
                buf.clear
              end
            end
          end
          i += 1
        end

        pieces << buf unless buf.empty?
        pieces
      end

      def top_level_pipe_positions(str)
        positions = []
        i = 0
        n = str.length
        in_ticks = 0

        while i < n
          ch = str[i]
          if ch == "\\" && in_ticks == 0
            i += 2
            next
          elsif ch == "`"
            run = 1
            run += 1 while (i + run) < n && str[i + run] == "`"
            if in_ticks == 0
              in_ticks = run
            elsif run == in_ticks
              in_ticks = 0
            end
            i += run
            next
          elsif ch == "|" && in_ticks == 0
            positions << i
          end
          i += 1
        end

        positions
      end

      def colon_leadin_line?(body)
        stripped = body.strip
        stripped.length <= 70 && stripped.match?(COLON_LEADIN_RE)
      end

      def split_topic_label_prefix(body)
        return [nil, body] unless body =~ TOPIC_LABEL_RE

        raw_label = Regexp.last_match(1)
        rest = body[raw_label.length..]
        core = raw_label.sub(/(?::\*\*[ \t]+|:[ \t]+|：[ \t]*)\z/, "").gsub("**", "").strip
        return [nil, body] if core.empty?
        return [nil, body] if core.match?(/\Ahttps?\z/i)
        return [nil, body] if core.match?(SENTENCE_PREDICATE_LABEL_RE)
        return [nil, body] unless balanced_inline_delimiters?(raw_label)

        [raw_label, rest]
      end

      def balanced_inline_delimiters?(str)
        str.count("`").even? &&
          str.count('"').even? &&
          str.scan("**").length.even? &&
          str.count("(") == str.count(")") &&
          str.count("（") == str.count("）") &&
          str.count("[") == str.count("]") &&
          str.count("「") == str.count("」")
      end

      def json_payload_line?(stripped)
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
