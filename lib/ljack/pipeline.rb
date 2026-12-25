# frozen_string_literal: true

require "fileutils"
require "json"
require_relative "markdown/framing"
require_relative "text/masker"
require_relative "guards/integrity"
require_relative "llm/client"

module Ljack
  # Single-sentence Japanese naturalization orchestrator:
  #   1. Separate Markdown structural syntax & table cells (`Markdown::Framing`) and mask
  #      inline code, URLs, and literal quotes (`Text::Masker`)
  #   2. Naturalize standalone single-sentence prose via local LLM (`Llm::Client`)
  #   3. Verify word-independent structural & diff conservation (`Guards::Integrity`),
  #      falling back safely to original text if violated, then restore masks
  class Pipeline
    JAPANESE_CHAR_RE = /[ぁ-んァ-ヶ一-龥]/.freeze
    SHORT_EDITION_CALQUE_RE = /(?:推奨|必要|最小|最低|対象|固定|指定|同じ|古い|新しい)[なの]?版/.freeze
    TABLE_CLAUSE_CUE_RE = /[がをにでとはもへ]|から|まで|より|なら|ため|ので|[ぁ-ん]{2,}/.freeze

    MIN_PROSE_CHARS = 10
    MIN_HEADING_CHARS = 12
    MAX_NOUN_LABEL_CELL_CHARS = 24

    attr_reader :config, :llm_client

    def initialize(config, rewriter: nil)
      @config = config
      @rewriter = rewriter
      @llm_client = if @rewriter.nil? && config.llm_url && !config.llm_url.strip.empty?
                      Llm::Client.new(config)
                    end
    end

    def transform(text)
      return text if text.nil? || text.strip.empty?
      return text if Markdown::Framing.structural_skip?(text)
      return transform_table_row(text) if Markdown::Framing.table_row?(text)

      transform_prose_line(text, in_table_cell: false)
    end

    def warmup
      @llm_client&.warmup
    end

    def shutdown
      @llm_client&.shutdown
    end

    def valid_output?(candidate, masked, placeholders)
      guard_rejection_reason(candidate, masked, placeholders).nil?
    end

    def guard_rejection_reason(candidate, masked, placeholders, strict_register: false)
      Guards::Integrity.rejection_reason(
        candidate,
        masked,
        placeholders,
        strict_register: strict_register
      )
    end

    private

    def transform_table_row(line)
      rebuilt = Markdown::Framing.rewrite_table_row(line) do |cell_sentence|
        transform_prose_line(cell_sentence, in_table_cell: true)
      end

      if @config.log_rewrites && rebuilt != line
        $stderr.puts("[ljack rewrite] #{line.inspect} => #{rebuilt.inspect}")
      end
      append_corpus_dump(line, rebuilt, rebuilt, nil) if @config.dump_corpus_path && rebuilt != line

      rebuilt
    end

    def transform_prose_line(text, in_table_cell: false)
      if in_table_cell
        md_prefix = ""
        md_suffix = ""
        body = text
        unlabeled_bullet = false
      else
        frame = Markdown::Framing.extract_line_frame(text, min_heading_chars: MIN_HEADING_CHARS)
        return text if frame.skip

        md_prefix = frame.prefix
        md_suffix = frame.suffix.to_s
        body = frame.body
        unlabeled_bullet = frame.bullet && !frame.has_topic_label
      end

      stripped_body = body.strip
      if stripped_body.length < MIN_PROSE_CHARS && !(in_table_cell && stripped_body.match?(SHORT_EDITION_CALQUE_RE))
        return text
      end
      if in_table_cell && stripped_body.length <= MAX_NOUN_LABEL_CELL_CHARS &&
         !stripped_body.match?(SHORT_EDITION_CALQUE_RE) && !stripped_body.match?(TABLE_CLAUSE_CUE_RE)
        return text
      end

      masked, placeholders = Text::Masker.mask(body)
      return text unless Guards::Integrity.strip_placeholders(masked, placeholders).match?(JAPANESE_CHAR_RE)

      candidate = generate_candidate(masked)
      if candidate.is_a?(String)
        candidate = candidate.gsub(/`(__LJACK_PH_\d+__)`/, '\1')
        candidate = trim_spurious_quote_placeholder_spaces(candidate, masked, placeholders)
        candidate = candidate.gsub(/[\r\n]+/, " ") if in_table_cell
        candidate = candidate.sub(/。\z/, "") unless masked.rstrip.match?(/[。！？!?]\z/)
      end

      strict_reg = in_table_cell || unlabeled_bullet
      rejection_reason = guard_rejection_reason(
        candidate,
        masked,
        placeholders,
        strict_register: strict_reg
      )
      rewritten = rejection_reason.nil? ? candidate : masked

      final_text = "#{md_prefix}#{Text::Masker.unmask(rewritten, placeholders)}#{md_suffix}"
      candidate_text = candidate.is_a?(String) ? "#{md_prefix}#{Text::Masker.unmask(candidate, placeholders)}#{md_suffix}" : nil

      unless in_table_cell
        if @config.log_rewrites
          if final_text != text
            $stderr.puts("[ljack rewrite] #{text.inspect} => #{final_text.inspect}")
          elsif rejection_reason && candidate && candidate != masked
            $stderr.puts("[ljack guard-rejected:#{rejection_reason}] #{text.inspect} =x=> #{candidate_text.inspect}")
          end
        end
        append_corpus_dump(text, candidate_text, final_text, rejection_reason) if @config.dump_corpus_path
      end

      final_text
    end

    def generate_candidate(masked)
      if @rewriter
        @rewriter.call(masked)
      elsif @llm_client
        @llm_client.generate(masked)
      else
        masked
      end
    end

    def append_corpus_dump(input_text, candidate_text, final_text, rejection_reason)
      path = File.expand_path(@config.dump_corpus_path)
      FileUtils.mkdir_p(File.dirname(path))
      record = {
        input: input_text,
        candidate: candidate_text,
        output: final_text,
        guard: (rejection_reason || :ok).to_s
      }
      File.open(path, "a", encoding: "UTF-8") { |f| f.puts(JSON.generate(record)) }
    rescue StandardError => e
      $stderr.puts("[ljack corpus dump warning] #{e.class}: #{e.message}")
    end

    ENV_CODE_PLACEHOLDER_RE = /\A`+(?:production|development|test|staging|preview|local|ci)`+\z/i.freeze

    def trim_spurious_quote_placeholder_spaces(str, masked_source, placeholders)
      return str if placeholders.nil? || placeholders.empty?

      cleaned = str.dup
      placeholders.each_with_index do |orig, idx|
        token = "#{Text::Masker::PLACEHOLDER_PREFIX}#{idx}#{Text::Masker::PLACEHOLDER_SUFFIX}"
        next unless cleaned.include?(token)

        # Because inline code is opaque (`__LJACK_PH_N__`) to the LLM, strip any newly
        # appended `環境` suffix unless the masked code token actually names an environment.
        if orig.start_with?("`") && !orig.match?(ENV_CODE_PLACEHOLDER_RE) &&
           !masked_source.match?(/#{Regexp.escape(token)}[ \t]*環境/)
          cleaned.gsub!(/#{Regexp.escape(token)}([ \t]*)環境[ \t]*/, "#{token}\\1")
        end

        next unless orig.start_with?("「", "『")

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
