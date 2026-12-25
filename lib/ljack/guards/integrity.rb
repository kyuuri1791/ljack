# frozen_string_literal: true

require_relative "../text/masker"

module Ljack
  module Guards
    # Minimal mechanical & basic-conservation output guards:
    #   1. Placeholder (`__LJACK_PH_N__`), ASCII identifier, numeric literal, and Markdown
    #      delimiter conservation
    #   2. Sentence-final polarity (affirmative/negative) and polite/plain register & mood
    #      conservation
    #   3. Unreplaced Kanji-compound drop check (blocks accidentally omitting a 2+ Kanji
    #      term such as `ENVの変更` -> `ENV` when no replacement content was inserted)
    module Integrity
      ASCII_TERM_RE = /[A-Za-z][A-Za-z0-9_.\-]{1,}/.freeze
      NUMBER_RE = /\d+(?:\.\d+)?/.freeze
      STANDALONE_ONE_RE = /(?<![0-9A-Za-z._\-])1(?![0-9])/.freeze
      IDIOMATIC_ONE_RE = /(?<![0-9A-Za-z._\-])1(?:つ|度|番|通り)/.freeze
      KANJI_ONE_EQUIV_RE = /一(?:つ|度|番|通り)/.freeze

      PUNCTUATION_ONLY_RE = /[、。,\s]/.freeze

      TERMINAL_NEGATION_RE = /(?:ない|ません|できません|できない|ありません|禁止|不可|不要|非対応|無効)\*{0,2}(?:[（(][^）)\n]+[）)])?(?:です)?\*{0,2}[。！!？?ねよ]*\z/.freeze
      DOUBLE_NEGATION_RE = /(?:(?:ない|ず|なしに|なく|ぬ).*(?:ない|ません|ありません|できません|できない)|(?:わけ|こと|もの)では(?:ない|ありません)|(?:珍しく|少なく|悪く|難しく|不思議では)(?:ない|ありません)|ざるを得ない|ほかない)/.freeze
      NEGATIVE_SEMANTIC_CUE_RE = /(?:ない|ません|ず|ぬ|防|避|解消|抑|禁|不可|不要|非|未|無|難|無理|失敗|エラー|必須|必要|制限|省略|除|妨|阻|残)/.freeze

      POLITE_ENDING_RE = /(?:です|ます|ません|でした|ました|ください|ましょう|でしょうか)\*{0,2}(?:[（(][^）)\n]+[）)])?\*{0,2}[。！!？?ねよ]*\z/.freeze
      FRAGMENT_PERIOD_ALLOW_RE = /(?:[一-龥ァ-ヶA-Za-z0-9％%＞>」』】）)\*]|[一-龥][いきぎしじちぢにひびぴみり]|など|のみ|だけ|ほど|くらい|ぐらい|ごろ|まで|前後|程度|未満|以上|以下|以内)\*{0,2}。\z/.freeze
      REQUEST_ENDING_RE = /(?:ください|ましょう)\*{0,2}[。！!]?\z/.freeze
      QUESTION_ENDING_RE = /(?:[？?]\*{0,2}|(?:でしょうか|ますか|ですか)\*{0,2}[。]?)\z/.freeze

      KANJI2_RE = /[一-龥]{2,}/.freeze
      CONTENT_CHAR_RE = /[一-龥ァ-ヶー0-9A-Za-z]/.freeze
      PARTICLE_ONLY_RE = /\A[はがをにでとものへや、。\s]*\z/.freeze
      PREFACE_WRAPPER_RE = /\A[^、。]{1,10}(?:として|ことに)、\z/.freeze
      DROPPABLE_FILLER_KANJI = %w[可能 使用 事実 一緒 場合].freeze

      module_function

      def rejection_reason(candidate, masked, placeholders, strict_register: false)
        return :empty if candidate.nil? || candidate.strip.empty?

        placeholders.each_index do |idx|
          token = "#{Text::Masker::PLACEHOLDER_PREFIX}#{idx}#{Text::Masker::PLACEHOLDER_SUFFIX}"
          next unless masked.include?(token)

          return :missing_placeholder unless candidate.scan(token).length == 1
        end

        clean_masked = strip_placeholders(masked, placeholders)
        clean_candidate = strip_placeholders(candidate, placeholders)
        return nil if clean_masked == clean_candidate

        return :ascii_terms_changed unless ascii_terms_preserved?(clean_masked, clean_candidate)
        return :numbers_changed unless numbers_preserved?(clean_masked, clean_candidate)
        return :polarity_inverted if terminal_polarity_inverted?(clean_masked, clean_candidate)
        return :polite_register_changed if polite_register_violated?(clean_masked, clean_candidate, strict: strict_register)
        return :request_mood_lost if clean_masked.match?(REQUEST_ENDING_RE) && !clean_candidate.match?(REQUEST_ENDING_RE)
        return :request_mood_injected if !clean_masked.match?(REQUEST_ENDING_RE) && clean_candidate.match?(REQUEST_ENDING_RE)
        return :question_mood_lost if clean_masked.match?(QUESTION_ENDING_RE) != clean_candidate.match?(QUESTION_ENDING_RE)
        return :markdown_delimiters_changed unless markdown_delimiters_preserved?(clean_masked, clean_candidate)
        return :content_dropped if content_dropped?(clean_masked, clean_candidate)

        if clean_masked.gsub(PUNCTUATION_ONLY_RE, "") == clean_candidate.gsub(PUNCTUATION_ONLY_RE, "")
          return :punctuation_only
        end

        if clean_masked.length <= 90 &&
           clean_masked.scan(/[。！？]/).length <= 1 &&
           clean_candidate.scan(/[。！？]/).length >= 2
          return :sentence_split
        end

        return :too_short if masked.length >= 12 && candidate.length < (masked.length * 0.3)
        return :too_long if candidate.length > (masked.length * 2.5 + 32)
        return :low_char_precision if clean_masked.length >= 12 && char_precision(clean_candidate, clean_masked) < 0.40

        nil
      end

      def strip_placeholders(text, placeholders)
        return text if placeholders.nil? || placeholders.empty?

        s = text.dup
        placeholders.each_index do |idx|
          s.gsub!("#{Text::Masker::PLACEHOLDER_PREFIX}#{idx}#{Text::Masker::PLACEHOLDER_SUFFIX}", "")
        end
        s
      end

      def ascii_terms_preserved?(source, candidate)
        source.scan(ASCII_TERM_RE).uniq.sort == candidate.scan(ASCII_TERM_RE).uniq.sort
      end

      def numbers_preserved?(source, candidate)
        src_nums = source.scan(NUMBER_RE).uniq.sort
        cand_nums = candidate.scan(NUMBER_RE).uniq.sort
        return true if src_nums == cand_nums

        if (src_nums - cand_nums) == ["1"] && (cand_nums - src_nums).empty?
          all_ones = source.scan(STANDALONE_ONE_RE).length
          idiomatic_ones = source.scan(IDIOMATIC_ONE_RE).length
          if all_ones > 0 && all_ones == idiomatic_ones &&
             (candidate.match?(KANJI_ONE_EQUIV_RE) || source.include?("1つの"))
            return true
          end
        end

        false
      end

      def polite_register_violated?(source, candidate, strict: false)
        src_polite = source.match?(POLITE_ENDING_RE)
        cand_polite = candidate.match?(POLITE_ENDING_RE)
        return false if src_polite == cand_polite
        return true if strict
        return true if src_polite && !cand_polite

        !source.strip.match?(FRAGMENT_PERIOD_ALLOW_RE)
      end

      def terminal_polarity_inverted?(source, candidate)
        return false if source.match?(DOUBLE_NEGATION_RE)

        src_term_neg = source.match?(TERMINAL_NEGATION_RE)
        cand_term_neg = candidate.match?(TERMINAL_NEGATION_RE)

        if src_term_neg && !cand_term_neg
          !candidate.match?(NEGATIVE_SEMANTIC_CUE_RE)
        elsif !src_term_neg && cand_term_neg
          !source.match?(NEGATIVE_SEMANTIC_CUE_RE) && !candidate.match?(DOUBLE_NEGATION_RE)
        else
          false
        end
      end

      # Checks only whether a 2+ Kanji compound in `source` was deleted outright
      # without any replacement content in that clause (e.g. `ENVの変更` -> `ENV`).
      def content_dropped?(source, candidate)
        opcodes = diff_opcodes(source, candidate)
        return false if opcodes.empty?

        opcodes.each do |_tag, i1, i2, del_s, ins_s|
          next if del_s.match?(PREFACE_WRAPPER_RE)

          kanji_words = del_s.scan(KANJI2_RE) - DROPPABLE_FILLER_KANJI
          next if kanji_words.empty?
          next if ins_s.match?(CONTENT_CHAR_RE)
          next unless ins_s.match?(PARTICLE_ONLY_RE)

          clause_ins = opcodes.filter_map do |t2, ii1, ii2, _d2, ins2|
            next if t2 == :delete || (ii1 == i1 && ii2 == i2)

            ins2 if same_clause?(source, i1, ii1)
          end.join
          next if clause_ins.match?(CONTENT_CHAR_RE)

          missing = kanji_words.reject do |w|
            (0..(w.length - 2)).any? { |k| candidate.include?(w[k, 2]) } ||
              w.chars.all? { |ch| candidate.include?(ch) }
          end
          return true unless missing.empty?
        end

        false
      end

      def same_clause?(source, pos_a, pos_b)
        lo, hi = pos_a < pos_b ? [pos_a, pos_b] : [pos_b, pos_a]
        span = source[lo...hi]
        !span.include?("、") && !span.include?("。")
      end

      def diff_opcodes(source, candidate)
        src_chars = source.chars
        cand_chars = candidate.chars
        n = src_chars.length
        m = cand_chars.length
        return [] if n * m > 40_000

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

        ops = []
        i = 0
        j = 0
        while i < n || j < m
          if i < n && j < m && src_chars[i] == cand_chars[j]
            i += 1
            j += 1
          else
            i_start = i
            j_start = j
            while i < n || j < m
              break if i < n && j < m && src_chars[i] == cand_chars[j]

              if i < n && (j == m || dp[i + 1][j] >= dp[i][j + 1])
                i += 1
              else
                j += 1
              end
            end
            tag = if i_start == i
                    :insert
                  elsif j_start == j
                    :delete
                  else
                    :replace
                  end
            ops << [tag, i_start, i, source[i_start...i], candidate[j_start...j]]
          end
        end

        ops
      end

      def markdown_delimiters_preserved?(source, candidate)
        return false unless source.count("[") == candidate.count("[")
        return false unless source.count("]") == candidate.count("]")
        return false unless source.count('"') == candidate.count('"')
        return false unless source.count("|") == candidate.count("|")
        return false if !source.include?("｜") && candidate.include?("｜")
        return false unless corner_brackets_valid?(source, candidate, "「", "」")
        return false unless corner_brackets_valid?(source, candidate, "『", "』")
        return false unless source.scan("**").length == candidate.scan("**").length

        src_open_parens = source.count("(") + source.count("（")
        src_close_parens = source.count(")") + source.count("）")
        cand_open_parens = candidate.count("(") + candidate.count("（")
        cand_close_parens = candidate.count(")") + candidate.count("）")
        if src_open_parens == src_close_parens
          return false unless cand_open_parens == cand_close_parens && cand_open_parens == src_open_parens
        else
          return false unless cand_open_parens == src_open_parens && cand_close_parens == src_close_parens
        end

        true
      end

      def corner_brackets_valid?(source, candidate, open_ch, close_ch)
        src_open = source.count(open_ch)
        src_close = source.count(close_ch)
        cand_open = candidate.count(open_ch)
        cand_close = candidate.count(close_ch)

        if src_open == src_close
          cand_open == cand_close && cand_open <= src_open
        else
          cand_open == src_open && cand_close == src_close
        end
      end

      def char_precision(candidate, source)
        return 1.0 if candidate.empty?

        source_counts = Hash.new(0)
        source.each_char { |ch| source_counts[ch] += 1 }

        matched = 0
        candidate.each_char do |ch|
          if source_counts[ch] > 0
            matched += 1
            source_counts[ch] -= 1
          end
        end

        matched.to_f / candidate.length
      end
    end
  end
end
