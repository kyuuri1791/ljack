# frozen_string_literal: true

require "fileutils"
require "json"
require_relative "text/masker"
require_relative "llm/client"

module Ljack
  # End-to-end text transformation pipeline:
  #   1. Preserve Markdown structural prefixes (headings, bullets, blockquotes) and mask inline code / URLs
  #   2. Rewrite prose via a local LLM (OpenAI-compatible HTTP endpoint) or injected rewriter
  #   3. Verify output integrity guards (placeholders, ASCII tech terms, numbers, negation polarity,
  #      speech-act mood, Markdown delimiters, repetition, drift) and restore masked spans verbatim
  class Pipeline
    MARKDOWN_PREFIX_RE = /\A([ \t]*(?:\#{1,6}[ \t]+(?:(?:\d+\.|[\(（]\d+[\)）])[ \t]+)?|[-*+][ \t]+|\d+\.[ \t]+|>[ \t]+|[→⇒▶▸・][ \t]+)|[ \t]+)/
    HEADING_PREFIX_RE = /\A[ \t]*\#{1,6}[ \t]+/
    TOPIC_LABEL_RE = /\A(\*\*[^*\n、。，．！？!?]{1,35}:\*\*[ \t]+|[^:：\n、。，．！？!?]{1,35}(?:(?::[ \t]+)|(?:：[ \t]*)))/
    SENTENCE_PREDICATE_LABEL_RE = /(?:です|ます|でした|ました|ません|ください|でしょう)\z/
    TABLE_ROW_RE = /\A[ \t]*\||\|[ \t]*\z|\A[ \t]*:?-{2,}:?[ \t]*(?:\|[ \t]*:?-{2,}:?[ \t]*)+\z/
    TABLE_SEPARATOR_RE = /\A[ \t]*\|?[ \t]*:?-{2,}:?[ \t]*(?:\|[ \t]*:?-{2,}:?[ \t]*)+\|?[ \t]*\z/
    TABLE_BR_SPLIT_RE = /(<br\s*\/?>)/i
    TABLE_SENTENCE_SPLIT_RE = /(?<=[。！？])/
    SHORT_EDITION_CALQUE_RE = /(?:推奨|必要|最小|最低|対象|固定|指定|同じ|古い|新しい)[なの]?版/
    HORIZONTAL_RULE_RE = /\A[ \t]*(?:[-*_][ \t]*){3,}\z/
    JAPANESE_CHAR_RE = /[ぁ-んァ-ヶ一-龥]/
    TERMINAL_NEGATION_RE = /(?:ない|ません|できません|できない|ありません|禁止|不可|不要|非対応|無効)(?:[（(][^）)\n]+[）)])?(?:です)?[。！!？?ねよ]*\z/
    DOUBLE_NEGATION_RE = /(?:(?:ない|ず|なしに|なく|ぬ).*(?:ない|ません|ありません|できません|できない)|(?:わけ|こと|もの)では(?:ない|ありません)|(?:珍しく|少なく|悪く|難しく|不思議では)(?:ない|ありません)|ざるを得ない|ほかない)/
    NEGATIVE_SEMANTIC_CUE_RE = /(?:ない|ません|ず|ぬ|防|避|解消|抑|禁|不可|不要|非|未|無|難|無理|失敗|エラー|必須|必要|制限|省略|除|妨|阻|残)/
    POLITE_ENDING_RE = /(?:です|ます|ません|でした|ました|ください|ましょう|でしょうか)(?:[（(][^）)\n]+[）)])?[。！!？?ねよ]*\z/
    FRAGMENT_PERIOD_ALLOW_RE = /(?:[一-龥ァ-ヶA-Za-z0-9％%＞>」』】）)]|[一-龥][いきぎしじちぢにひびぴみり]|など|のみ|だけ|ほど|くらい|ぐらい|ごろ|まで|前後|程度|未満|以上|以下|以内)。\z/
    REQUEST_ENDING_RE = /(?:ください|ましょう)[。！!]?\z/
    QUESTION_ENDING_RE = /(?:[？?]|(?:でしょうか|ますか|ですか)[。]?)\z/
    STUTTER_RE = /(.{2,12}?)\1/
    DOUBLE_ACCUSATIVE_RE = /かを(?![^を、。，．\n]{0,24}?(?:して|した|し[てた、]))[^、。，．\n]{0,40}?を(?:[ぁ-んァ-ヶ一-龥]{1,10}(?:する|します|して|した|できる|できます|ください)|検討|確認|検証|選択|指定|使用|利用|設定|変更|追加|削除|実行|試)/
    SAHEN_GUARD_NOUNS = "見直し|確認|検証|更新|設定|変更|修正|調査|調整|削除|追加|作成|検討|対策|対応|移行|導入|実装|再起動|初期化|監視|計測|比較|分析|設計|運用|管理|処理|実行|取得|保存"
    BROKEN_ACCUSATIVE_NOMINAL_RE = /を(?:#{SAHEN_GUARD_NOUNS})(?:が(?:必要|必須|重要|不可欠)|に(?:向[きく]|適し|かか|要す|使|利用|対応|伴|よる|より|よって)|の(?:際|前|後|ため|対象|結果|有無))/
    BROKEN_OKURIGANA_RE = /[書聞描置働防稼泳急呼運遊学読飲休進組住試押貸示使買扱洗従伴](?:る|れる|られる)/
    DOUBLE_POTENTIAL_RE = /(?:使える|書ける|読める|動かせる|減らせる|防げる|試せる|選べる|作れる|見つけられる|調べられる|直せる|変えられる|消せる|止められる|省ける|避けられる|抑えられる)こと[がもは]でき/
    CAUSATIVE_TARGET_RE = /に[ぁ-んァ-ヶ一-龥]{1,12}させ(?:る|ます|て|た|ない|ず)/
    BROKEN_CAUSATIVE_RE = /(?:など|側|プロセス|ワーカー|スレッド|systemd|OS|フレームワーク|ライブラリ|ツール|コンテナ|サーバー|クライアント)に(?:管理|処理|実行|担当|保持|監視|制御|生成|削除|更新|再起動)(?:する|します|して|した|できる|できます)/
    INTRANSITIVE_TENDENCY_RE = /(?:増え|減り|起き|発生し|壊れ|落ち|詰まり|遅くなり|溜まり|漏れ|失敗し|競合し)(?:やす[いく]|にく[いく]|がち)/
    TENDENCY_NOMINAL_RE = /[ぁ-ん一-龥](?:やすさ|にくさ)/
    TRANSITIVE_FLIP_RE = /を(?:増や|減ら|起こ|壊|落と|詰まら|遅く|溜め|漏ら)(?:す|します|して|した)/
    DISJUNCTIVE_CLAUSE_INJECT_RE = /[うくぐすつぬぶむる]か(?!どうか|否か|[をがはにでとものへ]|から|まで|より)[、 ]*[ぁ-んァ-ヶ一-龥]/
    CATAPHORIC_CUE_RE = /(?:次|以下|下記)のような/
    HEDGING_PRESERVE_RE = /(?:ほぼ|ほとんど|大体|大抵|概ね|あまり)/
    COLON_LEADIN_RE = /[:：][ \t]*\z/
    PUNCTUATION_ONLY_RE = /[、。,\s]/
    NUMBER_RE = /\d+(?:\.\d+)?/
    STANDALONE_ONE_RE = /(?<![0-9A-Za-z._\-])1(?![0-9])/
    IDIOMATIC_ONE_RE = /(?<![0-9A-Za-z._\-])1(?:つ|度|番|通り)/
    KANJI_ONE_EQUIV_RE = /一(?:つ|度|番|通り)/
    ASCII_TERM_RE = /[A-Za-z][A-Za-z0-9_.\-]{1,}/
    KATAKANA_TERM_RE = /[ァ-ヶー]{2,}/

    MIN_PROSE_CHARS = 10
    MIN_HEADING_CHARS = 12

    attr_reader :config, :llm_client

    def initialize(config, rewriter: nil)
      @config = config
      @rewriter = rewriter
      @llm_client = nil

      if @rewriter.nil? && config.llm_url && !config.llm_url.strip.empty?
        @llm_client = Llm::Client.new(config)
      end
    end

    def transform(text, context: nil)
      return text if text.nil? || text.strip.empty?
      return text if structural_markdown_line?(text)
      return transform_table_row(text) if markdown_table_row?(text)

      transform_prose_line(text, context: context, in_table_cell: false)
    end

    def warmup
      @llm_client&.warmup
    end

    def shutdown
      @llm_client&.shutdown
    end

    private

    def transform_prose_line(text, context: nil, in_table_cell: false)
      # Preserve Markdown structural prefixes (headings, bullets, blockquotes, continuation indents) verbatim
      md_prefix = ""
      body = text
      if !in_table_cell && text =~ MARKDOWN_PREFIX_RE
        md_prefix = Regexp.last_match(1)
        body = text[md_prefix.length..]
        return text if body.strip.empty?
      end

      is_heading = !in_table_cell && md_prefix.match?(HEADING_PREFIX_RE)
      return text if is_heading && body.strip.length < MIN_HEADING_CHARS
      return text if !in_table_cell && colon_leadin_line?(body)

      # Preserve leading topic/item labels such as "1. 自作の負荷試験ツール: ..." or "- **注意点**: ..."
      unless in_table_cell
        label_prefix, rest_body = split_topic_label_prefix(body)
        if label_prefix
          md_prefix = "#{md_prefix}#{label_prefix}"
          body = rest_body
          return text if body.strip.empty?
        end
      end

      stripped_body = body.strip
      if stripped_body.length < MIN_PROSE_CHARS && !(in_table_cell && stripped_body.match?(SHORT_EDITION_CALQUE_RE))
        return text
      end

      # Stage 1: Mask inline code / URLs
      masked, placeholders = Text::Masker.mask(body)

      # Skip non-Japanese prose (e.g., English changelogs, bare Markdown links) completely
      return text unless strip_placeholders(masked, placeholders).match?(JAPANESE_CHAR_RE)

      effective_context = normalize_context(context)

      # Stage 2: Rewrite masked prose with the local LLM (or injected rewriter)
      candidate = generate_candidate(masked, effective_context)
      if candidate.is_a?(String)
        candidate = candidate.gsub(/`(__LJACK_PH_\d+__)`/, '\1')
        candidate = trim_spurious_quote_placeholder_spaces(candidate, masked, placeholders)
        candidate = candidate.gsub(/[\r\n]+/, " ") if in_table_cell
        if !masked.rstrip.match?(/[。！？!?]\z/)
          candidate = candidate.sub(/。\z/, "")
        end
      end
      rejection_reason = guard_rejection_reason(
        candidate,
        masked,
        placeholders,
        context: effective_context,
        strict_register: in_table_cell
      )
      rewritten = rejection_reason.nil? ? candidate : masked

      # Stage 3: Restore inline code / URLs and Markdown prefix
      restored_body = Text::Masker.unmask(rewritten, placeholders)
      final_text = "#{md_prefix}#{restored_body}"

      candidate_text = if candidate.is_a?(String)
                         "#{md_prefix}#{Text::Masker.unmask(candidate, placeholders)}"
                       end

      if @config.log_rewrites && !in_table_cell
        if final_text != text
          $stderr.puts("[ljack rewrite] #{text.inspect} => #{final_text.inspect}")
        elsif rejection_reason && candidate && candidate != masked
          $stderr.puts("[ljack guard-rejected:#{rejection_reason}] #{text.inspect} =x=> #{candidate_text.inspect}")
        end
      end

      append_corpus_dump(text, candidate_text, final_text, rejection_reason, effective_context) if @config.dump_corpus_path && !in_table_cell

      final_text
    end

    def colon_leadin_line?(body)
      stripped = body.strip
      stripped.length <= 70 && stripped.match?(COLON_LEADIN_RE)
    end

    def structural_markdown_line?(text)
      stripped = text.strip
      return true if stripped.match?(HORIZONTAL_RULE_RE)
      return true if stripped.match?(TABLE_SEPARATOR_RE)
      return true if json_payload_line?(stripped)

      false
    end

    def markdown_table_row?(text)
      return false if text.include?("\n")

      stripped = text.strip
      return false if stripped.empty? || stripped.match?(TABLE_SEPARATOR_RE)

      unmasked = stripped.gsub(/`+[^`]*`+/, "").gsub('\\|', "")
      unmasked.start_with?("|") || unmasked.end_with?("|") || unmasked.count("|") >= 2
    end

    def transform_table_row(line)
      positions = top_level_pipe_positions(line)
      return line if positions.empty?

      # Slice line around unescaped, outside-code `|` delimiters while keeping exact framing & spacing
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
        parts[idx] = transform_table_cell(parts[idx])
      end

      rebuilt = parts.join("|")
      return line unless top_level_pipe_positions(rebuilt).length == positions.length

      if @config.log_rewrites && rebuilt != line
        $stderr.puts("[ljack rewrite] #{line.inspect} => #{rebuilt.inspect}")
      end
      append_corpus_dump(line, rebuilt, rebuilt, nil, nil) if @config.dump_corpus_path && rebuilt != line

      rebuilt
    end

    def transform_table_cell(raw_cell)
      return raw_cell unless raw_cell =~ /\A([ \t]*)(.*?)([ \t]*)\z/m

      lead_ws = Regexp.last_match(1)
      content = Regexp.last_match(2)
      trail_ws = Regexp.last_match(3)
      return raw_cell if content.empty?

      # Preserve inline <br> / <br/> tags verbatim and naturalize each sub-block sentence by sentence
      br_tokens = content.split(TABLE_BR_SPLIT_RE)
      rewritten_tokens = br_tokens.map do |tok|
        if tok.match?(/\A#{TABLE_BR_SPLIT_RE}\z/)
          tok
        else
          transform_table_cell_sentences(tok)
        end
      end
      joined = rewritten_tokens.join
      return raw_cell unless top_level_pipe_positions(joined).empty?

      "#{lead_ws}#{joined}#{trail_ws}"
    end

    def transform_table_cell_sentences(cell_text)
      pieces = split_table_cell_sentences(cell_text)
      return cell_text if pieces.empty?

      cell_ctx = []
      out = pieces.map do |piece|
        m = piece.match(/\A([ \t]*)(.*?)([ \t]*)\z/m)
        p_lead = m[1]
        p_core = m[2]
        p_trail = m[3]
        if p_core.empty?
          piece
        else
          rewritten_core = transform_prose_line(p_core, context: cell_ctx.empty? ? nil : cell_ctx, in_table_cell: true)
          cleaned_ctx = rewritten_core.strip
          if cleaned_ctx.length >= 4 && cleaned_ctx.length <= 140
            cell_ctx << cleaned_ctx
            cell_ctx.shift while cell_ctx.length > 2
          end
          "#{p_lead}#{rewritten_core}#{p_trail}"
        end
      end
      out.join
    end

    def split_table_cell_sentences(cell_text)
      pieces = []
      buf = +""
      in_ticks = 0
      sq_depth = 0
      dq_depth = 0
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
          when "。", "！", "？"
            if sq_depth == 0 && dq_depth == 0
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

    def json_payload_line?(stripped)
      return false unless (stripped.start_with?("{") && stripped.end_with?("}")) ||
                          (stripped.start_with?("[") && stripped.end_with?("]"))

      parsed = JSON.parse(stripped)
      parsed.is_a?(Hash) || parsed.is_a?(Array)
    rescue JSON::ParserError
      false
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
      return false unless str.count("`").even?
      return false unless str.count('"').even?
      return false unless str.scan("**").length.even?
      return false unless str.count("(") == str.count(")")
      return false unless str.count("（") == str.count("）")
      return false unless str.count("[") == str.count("]")
      return false unless str.count("「") == str.count("」")

      true
    end

    def normalize_context(context)
      max_n = @config.context_sentences.to_i
      return nil if max_n <= 0 || context.nil?

      lines = Array(context).map { |s| s.to_s.strip }.reject(&:empty?).last(max_n)
      lines.empty? ? nil : lines
    end

    def generate_candidate(masked, context = nil)
      if @rewriter
        @rewriter.arity == 1 ? @rewriter.call(masked) : @rewriter.call(masked, context)
      elsif @llm_client
        @llm_client.generate(masked, context: context)
      else
        masked
      end
    end

    # Guards against local LLMs corrupting/dropping placeholders, ASCII tech terms,
    # numbers, terminal polarity, or producing severely truncated / runaway outputs.
    # ASCII terms and numbers are compared as sets (uniq.sort) so deduplicating repeated
    # technical nouns within a sentence (e.g. "Ruby ... Ruby" -> "Ruby") is permitted
    # while hallucinating new identifiers/numbers or dropping all occurrences is blocked.
    def valid_output?(candidate, masked, placeholders, context: nil)
      guard_rejection_reason(candidate, masked, placeholders, context: context).nil?
    end

    def guard_rejection_reason(candidate, masked, placeholders, context: nil, strict_register: false)
      return :empty if candidate.nil? || candidate.strip.empty?

      placeholders.each_index do |idx|
        token = "#{Text::Masker::PLACEHOLDER_PREFIX}#{idx}#{Text::Masker::PLACEHOLDER_SUFFIX}"
        next unless masked.include?(token)

        return :missing_placeholder unless candidate.scan(token).length == 1
      end

      clean_masked = strip_placeholders(masked, placeholders)
      clean_candidate = strip_placeholders(candidate, placeholders)

      # Preserve ASCII technical identifier vocabulary (allows deduplicating terms within the
      # sentence or already established in `context`, while blocking typos/injections/ungrounded drops)
      return :ascii_terms_changed unless ascii_terms_preserved?(clean_masked, clean_candidate, context)

      # Block hallucinated Katakana loanword nouns (e.g. 「壊れ方」 -> 「バグの挙動」) unless grounded in source/context or an established calque replacement
      return :katakana_terms_changed unless katakana_terms_preserved?(clean_masked, clean_candidate, context)

      # Preserve numeric literal vocabulary as a set (allows deduplication & "1つの" -> "一つの", blocks value edits like 32px->16px)
      return :numbers_changed unless numbers_preserved?(clean_masked, clean_candidate)

      # Block accidental terminal negation flips while allowing double-negation & clause rephrasings
      return :polarity_inverted if terminal_polarity_inverted?(clean_masked, clean_candidate)

      # Preserve polite vs plain/bullet-heading register, while allowing period-terminated
      # noun fragments (e.g. 「254台 × 数十ポートで約1万接続。」「〜確認など。」) to gain a polite predicate
      return :polite_register_changed if polite_register_violated?(clean_masked, clean_candidate, strict: strict_register)

      # Preserve request & question speech-act mood (e.g. 「〜ください」 must not turn into 「〜ことがあります」)
      return :request_mood_lost if clean_masked.match?(REQUEST_ENDING_RE) && !clean_candidate.match?(REQUEST_ENDING_RE)
      return :question_mood_lost if clean_masked.match?(QUESTION_ENDING_RE) && !clean_candidate.match?(QUESTION_ENDING_RE)

      # Preserve Markdown link/emphasis/quote delimiters so brackets & bold never break
      return :markdown_delimiters_changed unless markdown_delimiters_preserved?(clean_masked, clean_candidate)

      # Ignore punctuation/whitespace-only tweaks (e.g. adding/removing 「、」 or trailing 「。」)
      if clean_masked != clean_candidate &&
         clean_masked.gsub(PUNCTUATION_ONLY_RE, "") == clean_candidate.gsub(PUNCTUATION_ONLY_RE, "")
        return :punctuation_only
      end

      # Reject newly introduced stutter / phrase repetition (e.g. 「ことがあることが」「ですです」)
      return :new_stutter if has_new_stutter?(clean_candidate, clean_masked)

      # Reject ungrammatical double-accusative corruption of disjunctive 「AかBを検討」 -> 「AかをBを検討」
      if !clean_masked.match?(DOUBLE_ACCUSATIVE_RE) && clean_candidate.match?(DOUBLE_ACCUSATIVE_RE)
        return :double_accusative
      end

      # Reject particle blend 「Xの見直しが必要です」 -> 「Xを見直しが必要です」 or 「Xの検証に向きます」 -> 「Xを検証に向きます」
      if !clean_masked.match?(BROKEN_ACCUSATIVE_NOMINAL_RE) && clean_candidate.match?(BROKEN_ACCUSATIVE_NOMINAL_RE)
        return :broken_case_particle
      end

      # Reject impossible Godan verb okurigana blends (e.g. 「書くこともできます」 -> 「書ることもできます」)
      # and double-potential blends (e.g. 「使えることができます」)
      if !clean_masked.match?(BROKEN_OKURIGANA_RE) && clean_candidate.match?(BROKEN_OKURIGANA_RE)
        return :broken_okurigana
      end
      if !clean_masked.match?(DOUBLE_POTENTIAL_RE) && clean_candidate.match?(DOUBLE_POTENTIAL_RE)
        return :double_potential
      end

      # Prevent silently dropping degree qualifier 「ほぼ」 into an absolute statement
      if clean_masked.include?("ほぼ") && !clean_candidate.match?(HEDGING_PRESERVE_RE)
        return :qualifier_dropped
      end

      # Prevent dropping causative suffix while leaving dative 「に」 (e.g. 「systemdなどに管理させます」 -> 「systemdなどに管理します」)
      if clean_masked.match?(CAUSATIVE_TARGET_RE) &&
         !clean_masked.match?(BROKEN_CAUSATIVE_RE) &&
         clean_candidate.match?(BROKEN_CAUSATIVE_RE)
        return :broken_causative
      end

      # Prevent flipping intransitive tendency into transitive intent (e.g. 「メモリが増えやすい場合」 -> 「メモリを増やす場合」)
      # or dropping nominalized degree/ease suffixes (e.g. 「選ばれやすさ」 -> 「選択肢」)
      if clean_masked.match?(INTRANSITIVE_TENDENCY_RE) &&
         !clean_candidate.match?(/(?:やす[いく]|にく[いく]|がち|傾向)/) &&
         !clean_masked.match?(TRANSITIVE_FLIP_RE) &&
         clean_candidate.match?(TRANSITIVE_FLIP_RE)
        return :tendency_inverted
      end
      if clean_masked.match?(TENDENCY_NOMINAL_RE) &&
         !clean_candidate.match?(/(?:やす[さいく]|にく[さいく]|度合|確率|割合|頻度|傾向)/)
        return :tendency_nominal_dropped
      end

      # Block pedantic/unnatural injections and semantic nuance shifts
      return :unnatural_injection if !clean_masked.include?("否") && clean_candidate.include?("否か")
      return :unnatural_injection if !clean_masked.include?("生硬") && clean_candidate.include?("生硬")
      return :nuance_shifted if clean_masked.include?("返答") && !clean_candidate.include?("返答") && clean_candidate.include?("返信")
      return :nuance_shifted if clean_masked.include?("硬い") && !clean_candidate.include?("硬い") && clean_candidate.include?("強い")
      if clean_masked.include?("をそのまま") && !clean_candidate.include?("そのまま") && clean_candidate.include?("のまま")
        return :nuance_shifted
      end

      # Block turning sequential conjunctive actions (「捨てて元の文に戻す」) into disjunctive 「捨てるか元の文に戻す」
      if !clean_masked.match?(/(?:か[、 ]*[ぁ-んァ-ヶ一-龥]|または|あるいは|もしくは)/) &&
         clean_candidate.match?(DISJUNCTIVE_CLAUSE_INJECT_RE)
        return :disjunction_injected
      end

      # Block splitting a single moderate sentence into multiple sentences mid-stream
      if clean_masked.length <= 90 &&
         clean_masked.scan(/[。！？]/).length <= 1 &&
         clean_candidate.scan(/[。！？]/).length >= 2
        return :sentence_split
      end

      # Preserve discourse/referential cues (「次のような」「前者/後者」「任意の」) that anchor surrounding context
      return :discourse_cue_dropped if discourse_cue_dropped?(clean_masked, clean_candidate)

      # Reject degenerate empty/severe-truncation or runaway outputs
      return :too_short if masked.length >= 12 && candidate.length < (masked.length * 0.3)
      return :too_long if candidate.length > (masked.length * 2.5 + 32)

      # Reject hallucinated drift whose character overlap with source is too low
      return :low_char_precision if clean_masked.length >= 12 && char_precision(clean_candidate, clean_masked) < 0.40

      nil
    end

    def ascii_terms_preserved?(source, candidate, context = nil)
      src_terms = source.scan(ASCII_TERM_RE).uniq
      cand_terms = candidate.scan(ASCII_TERM_RE).uniq
      return false unless (cand_terms - src_terms).empty?

      dropped = src_terms - cand_terms
      return true if dropped.empty?
      return false if context.nil?

      ctx_terms = Array(context).join("\n").scan(ASCII_TERM_RE).uniq
      (dropped - ctx_terms).empty?
    end

    def katakana_terms_preserved?(source, candidate, context = nil)
      src_terms = source.scan(KATAKANA_TERM_RE).uniq
      cand_terms = candidate.scan(KATAKANA_TERM_RE).uniq
      novel = cand_terms - src_terms
      return true if novel.empty?

      ctx_terms = context ? Array(context).join("\n").scan(KATAKANA_TERM_RE).uniq : []
      known_terms = (src_terms + ctx_terms).uniq
      known_chars = known_terms.join

      (novel - ctx_terms).all? do |term|
        known_terms.any? { |k| k.include?(term) } ||
          term.chars.all? { |ch| known_chars.include?(ch) } ||
          allowed_katakana_calque?(term, source)
      end
    end

    def allowed_katakana_calque?(term, source)
      case term
      when /\Aバージョン/
        source.match?(/版|上げ|更新|アップデート/)
      when "アップグレード", "アップデート"
        source.match?(/上げ|更新|移行/)
      when /\Aバックグラウンド/
        source.match?(/背景|非同期|裏/)
      when "アプリケーション"
        source.include?("アプリ")
      when "デフォルト"
        source.match?(/既定|標準|初期/)
      when "エラー"
        source.match?(/静かに失敗|サイレントに失敗|解決できずに止ま|\b[45]\d\d\b/)
      when "データ"
        source.match?(/バックフィル|レコード|値|行|カラム/)
      when "コード"
        source.match?(/書き方|実装|記述|プログラム/)
      when "リンク"
        source.match?(/URL|生存確認|参照/i)
      when "アクセス"
        source.match?(/生存確認|接続|到達/)
      when "シンプル"
        source.match?(/単純|簡潔/)
      when "スムーズ"
        source.include?("シームレス")
      when "スケール"
        source.include?("伸ばせ")
      when "コピーコスト"
        source.include?("タダ")
      when "リクエスト"
        source.include?("レスポンス")
      else
        false
      end
    end

    def numbers_preserved?(source, candidate)
      src_nums = source.scan(NUMBER_RE).uniq.sort
      cand_nums = candidate.scan(NUMBER_RE).uniq.sort
      return true if src_nums == cand_nums

      # Allow naturalizing calqued indefinite article / counter "1つの..." / "1度" / "1番"
      # into kanji ("一つの" / "一度" / "一番") or omitting redundant "1つの" when no other "1" literal exists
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

    def discourse_cue_dropped?(source, candidate)
      if source.match?(CATAPHORIC_CUE_RE) && !candidate.match?(/(?:次|以下|下記)/)
        return true
      end
      if source.include?("前者") && !candidate.include?("前者")
        return true
      end
      if source.include?("後者") && !candidate.include?("後者")
        return true
      end
      if source.include?("任意の") && !candidate.match?(/(?:任意|どの|あらゆる|すべて|不特定)/)
        return true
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

    def append_corpus_dump(input_text, candidate_text, final_text, rejection_reason, context = nil)
      path = File.expand_path(@config.dump_corpus_path)
      FileUtils.mkdir_p(File.dirname(path))
      record = {
        input: input_text,
        context: context,
        candidate: candidate_text,
        output: final_text,
        guard: (rejection_reason || :ok).to_s
      }
      File.open(path, "a", encoding: "UTF-8") { |f| f.puts(JSON.generate(record)) }
    rescue StandardError => e
      $stderr.puts("[ljack corpus dump warning] #{e.class}: #{e.message}")
    end

    def markdown_delimiters_preserved?(source, candidate)
      return false unless source.count("[") == candidate.count("[")
      return false unless source.count("]") == candidate.count("]")
      return false unless source.count('"') == candidate.count('"')
      return false if !source.include?("｜") && candidate.include?("｜")
      return false unless corner_brackets_valid?(source, candidate, "「", "」")
      return false unless corner_brackets_valid?(source, candidate, "『", "』")
      return false unless source.scan("**").length == candidate.scan("**").length

      src_open_parens = source.count("(") + source.count("（")
      src_close_parens = source.count(")") + source.count("）")
      if src_open_parens == src_close_parens
        cand_open_parens = candidate.count("(") + candidate.count("（")
        cand_close_parens = candidate.count(")") + candidate.count("）")
        return false unless cand_open_parens == cand_close_parens
      end

      true
    end

    def corner_brackets_valid?(source, candidate, open_ch, close_ch)
      src_open = source.count(open_ch)
      src_close = source.count(close_ch)
      cand_open = candidate.count(open_ch)
      cand_close = candidate.count(close_ch)

      if src_open == src_close
        # Unmasked scare-quotes may be kept or cleanly removed as a balanced pair,
        # never left unbalanced (e.g. 「...｜) and never added where none existed.
        cand_open == cand_close && cand_open <= src_open
      else
        cand_open == src_open && cand_close == src_close
      end
    end

    def has_new_stutter?(candidate, source)
      candidate.scan(STUTTER_RE).any? do |(unit)|
        repeated = "#{unit}#{unit}"
        !source.include?(repeated)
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

    def strip_placeholders(text, placeholders)
      return text if placeholders.nil? || placeholders.empty?

      s = text.dup
      placeholders.each_index do |idx|
        s.gsub!("#{Text::Masker::PLACEHOLDER_PREFIX}#{idx}#{Text::Masker::PLACEHOLDER_SUFFIX}", "")
      end
      s
    end

    def trim_spurious_quote_placeholder_spaces(str, masked_source, placeholders)
      return str if placeholders.nil? || placeholders.empty?

      cleaned = str.dup
      placeholders.each_with_index do |orig, idx|
        next unless orig.start_with?("「", "『")

        token = "#{Text::Masker::PLACEHOLDER_PREFIX}#{idx}#{Text::Masker::PLACEHOLDER_SUFFIX}"
        next unless cleaned.include?(token)

        unless masked_source.match?(/[ \t]#{Regexp.escape(token)}/)
          cleaned.gsub!(/([ぁ-んァ-ヶ一-龥、。！？」）])[ \t]+#{Regexp.escape(token)}/, "\\1#{token}")
        end
        unless masked_source.match?(/#{Regexp.escape(token)}[ \t]/)
          cleaned.gsub!(/#{Regexp.escape(token)}[ \t]+([ぁ-んァ-ヶ一-龥、。！？「（])/, "#{token}\\1")
        end
      end
      cleaned
    end
  end
end
