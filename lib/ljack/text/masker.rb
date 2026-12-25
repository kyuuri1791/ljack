# frozen_string_literal: true

module Ljack
  module Text
    # Masks inline code (`...`), URLs, book/title quotes (『...』), and *meta-linguistic /
    # literal* corner-bracketed quotes (「...」 used for examples of wording, UI labels,
    # error messages, short terms, or before/after pairs), while leaving explanatory or
    # emphasis clauses inside 「...」 unmasked so unnatural phrasing inside them is still naturalized.
    module Masker
      INLINE_CODE_RE = /`+[^`]+`+/.freeze
      URL_RE = %r{https?://[^\s\)\]>」』】]+}.freeze
      DOUBLE_CORNER_QUOTE_RE = /『[^『』\r\n]+』/.freeze
      SINGLE_CORNER_QUOTE_RE = /「([^「」\r\n]+)」/.freeze

      # Before/after contrast pairs: 「A」は「B」に / 「A」を「B」へ / 「A」→「B」
      QUOTE_CONTRAST_PAIR_RE = /「[^「」\r\n]+」[ \t]*(?:は|が|を|から|と|→|=>)[ \t、]*「[^「」\r\n]+」(?=[ \t]*(?:に|へ|と|として|へ変更|に変更|に変わ|に置き換))/.freeze

      # Enumerated quote list followed by exemplification / meta-linguistic cue: 「A」「B」といった...
      QUOTE_ENUM_MENTION_RE = /(?:「[^「」\r\n]+」[ \t、・やとか]*){2,}(?=[ \t]*(?:といった|のような|などの|という))/.freeze

      SPECIMEN_PLACEHOLDER_RE = /[〜～…]|\.\.\.|〇〇|××|\*\*|＿＿/.freeze
      FINITE_QUOTED_SENTENCE_RE = /(?:です|ます|ません|ました|でした|ください|でしょう)[。！？!?]*\z|[。！？]\z/.freeze
      NOMINAL_QUOTE_PARTICLE_RE = /\A[ \t]*(?:は|が|を|も|の|に|へ|から|より|や|など|のような|みたいに|そのまま|と(?:いった|いう|して|は|も|表示|出力|出[たるて]|記載|書かれ))/.freeze

      MENTION_AFTER_RE = /\A[ \t]*(?:(?:のような|といった|などの)[ \t、]*(?:[^。]{0,28}?(?:表現|言い回し|言い方|書き方|言葉|語句|文言|フレーズ|訳|直訳|翻訳調|表記|記述|メッセージ|エラー|警告|名前|名称))|(?:という|といった)[ \t]*(?:(?!(?:事実|こと|もの|点)[がはをもで、。])[一-龥ァ-ヶー]{2,14}|[^、。]{0,14}?(?:表現|言い回し|言い方|書き方|言葉|語句|文言|フレーズ|文(?:[、。がはをにでと]|$)|訳|直訳|翻訳調|表記|エラー|メッセージ|警告|ログ|出力|表示|通知|名前|名称|見出し|タイトル))|と(?:読みます|読む|返します|返す|扱います|扱う|扱って|解釈|定義)|(?:ボタン|メニュー|タブ|リンク|欄|項目|フィールド|画面|ダイアログ|ウィンドウ|キー|オプション|フラグ|コマンド|ラベル))/.freeze

      MENTION_BEFORE_RE = /(?:エラーメッセージ|エラー文|エラー表示|警告文|警告メッセージ|メッセージ|ログ|文言|文字列|フレーズ|見出し|タイトル|ボタン|メニュー|タブ|ラベル)[ \t:：の]*\z/.freeze

      MAX_SHORT_LITERAL_CHARS = 6
      PLACEHOLDER_PREFIX = "__LJACK_PH_"
      PLACEHOLDER_SUFFIX = "__"

      module_function

      def mask(text)
        placeholders = []
        masked = text

        [INLINE_CODE_RE, URL_RE, DOUBLE_CORNER_QUOTE_RE].each do |pattern|
          masked = masked.gsub(pattern) do |match|
            store_placeholder(placeholders, match)
          end
        end

        masked = mask_mentioned_corner_quotes(masked, placeholders)
        [masked, placeholders]
      end

      def unmask(text, placeholders)
        return text if placeholders.nil? || placeholders.empty?

        restored = text.dup
        # Restore in reverse index order so outer spans (e.g. 「`code` の例」) expand
        # before the inner placeholders they wrap.
        (placeholders.length - 1).downto(0) do |idx|
          original = placeholders[idx]
          token = "#{PLACEHOLDER_PREFIX}#{idx}#{PLACEHOLDER_SUFFIX}"
          # Block form prevents String#gsub from interpreting \0, \\, \& in `original`
          restored.gsub!(token) { original }
        end
        restored
      end

      def store_placeholder(placeholders, original)
        idx = placeholders.length
        placeholders << original
        "#{PLACEHOLDER_PREFIX}#{idx}#{PLACEHOLDER_SUFFIX}"
      end

      def mask_mentioned_corner_quotes(text, placeholders)
        return text unless text.include?("「")

        # 1. Mask explicit before/after contrast pairs and meta-linguistic quote enumerations
        working = text.gsub(QUOTE_CONTRAST_PAIR_RE) do |pair_span|
          pair_span.gsub(SINGLE_CORNER_QUOTE_RE) { |q| store_placeholder(placeholders, q) }
        end

        working = working.gsub(QUOTE_ENUM_MENTION_RE) do |enum_span|
          enum_span.gsub(SINGLE_CORNER_QUOTE_RE) { |q| store_placeholder(placeholders, q) }
        end

        return working unless working.include?("「")

        # 2. Inspect remaining individual 「...」 spans with surrounding context
        out = +""
        pos = 0
        while (m = working.match(SINGLE_CORNER_QUOTE_RE, pos))
          q_start = m.begin(0)
          q_end = m.end(0)
          full_quote = m[0]
          inner = m[1]

          out << working[pos...q_start]
          before = working[0...q_start]
          after = working[q_end..]

          if literal_or_mentioned_quote?(inner, before, after)
            out << store_placeholder(placeholders, full_quote)
          else
            out << full_quote
          end

          pos = q_end
        end

        out << working[pos..]
        out
      end

      def literal_or_mentioned_quote?(inner, before, after)
        stripped = inner.strip
        return true if stripped.length <= MAX_SHORT_LITERAL_CHARS
        return true if stripped.match?(SPECIMEN_PLACEHOLDER_RE)
        return true if after.match?(MENTION_AFTER_RE)
        return true if before.match?(MENTION_BEFORE_RE)
        if stripped.length <= 14 && !stripped.include?(PLACEHOLDER_PREFIX) &&
           after.match?(/\A[ \t]*(?:です|だ|である|でした|になります)[。、！？!?\s]*\z/)
          return true
        end
        if stripped.match?(FINITE_QUOTED_SENTENCE_RE) && after.match?(NOMINAL_QUOTE_PARTICLE_RE)
          return true
        end

        false
      end
    end
  end
end
