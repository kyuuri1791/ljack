# frozen_string_literal: true

require_relative "text/masker"

module Ljack
  # End-to-end text transformation pipeline:
  #   1. Preserve Markdown structural prefixes (headings, bullets, blockquotes) and mask inline code / URLs
  #   2. Rewrite prose exclusively via the ONNX Seq2Seq model (GVL-releasing InferenceWorker)
  #   3. Verify output integrity guards (placeholders, ASCII tech terms, numbers, negation polarity)
  #      and restore masked spans verbatim (falling back to original prose if any guard fails)
  class Pipeline
    MARKDOWN_PREFIX_RE = /\A([ \t]*(?:\#{1,6}[ \t]+|[-*+][ \t]+|\d+\.[ \t]+|>[ \t]+))/
    HEADING_PREFIX_RE = /\A[ \t]*\#{1,6}[ \t]+/
    TABLE_ROW_RE = /\A[ \t]*\||\|[ \t]*\z|\A[ \t]*:?-{2,}:?[ \t]*(?:\|[ \t]*:?-{2,}:?[ \t]*)+\z/
    HORIZONTAL_RULE_RE = /\A[ \t]*(?:[-*_][ \t]*){3,}\z/
    JAPANESE_CHAR_RE = /[ぁ-んァ-ヶ一-龥]/
    NEGATION_RE = /(?:ない|ません|できません|できない|ありません|禁止|不可|不要|非対応|無効)(?:[。！!？?]|です|か|が|の|ので|ため|よ|ね|\z)/
    REQUEST_ENDING_RE = /(?:ください|ましょう)[。！!]?\z/
    QUESTION_ENDING_RE = /(?:[？?]|(?:でしょうか|ますか|ですか)[。]?)\z/
    STUTTER_RE = /(.{2,12}?)\1/
    NUMBER_RE = /\d+(?:\.\d+)?/
    ASCII_TERM_RE = /[A-Za-z][A-Za-z0-9_.\-]{1,}/

    attr_reader :config, :onnx_worker

    def initialize(config, rewriter: nil)
      @config = config
      @rewriter = rewriter
      @onnx_worker = nil

      if @rewriter.nil? && config.model_dir
        require_relative "onnx/inference_worker"
        @onnx_worker = Onnx::InferenceWorker.new(
          config.model_dir,
          intra_op_num_threads: config.onnx_intra_op_threads
        )
      end
    end

    MIN_PROSE_CHARS = 10

    def transform(text)
      return text if text.nil? || text.strip.empty?
      return text if structural_markdown_line?(text)

      # Preserve Markdown structural prefixes (headings, bullets, blockquotes) verbatim
      md_prefix = ""
      body = text
      if text =~ MARKDOWN_PREFIX_RE
        md_prefix = Regexp.last_match(1)
        body = text[md_prefix.length..]
        return text if body.strip.empty?
      end

      return text if md_prefix.match?(HEADING_PREFIX_RE)
      return text if body.strip.length < MIN_PROSE_CHARS

      # Stage 1: Mask inline code / URLs
      masked, placeholders = Text::Masker.mask(body)

      # Skip non-Japanese prose (e.g., English changelogs, bare Markdown links) completely
      return text unless strip_placeholders(masked, placeholders).match?(JAPANESE_CHAR_RE)

      # Stage 2: Rewrite masked prose with the ONNX Seq2Seq model (or injected rewriter)
      candidate = generate_candidate(masked)
      rewritten = valid_onnx_output?(candidate, masked, placeholders) ? candidate : masked

      # Stage 3: Restore inline code / URLs and Markdown prefix
      restored_body = Text::Masker.unmask(rewritten, placeholders)
      final_text = "#{md_prefix}#{restored_body}"

      if @config.log_rewrites && final_text != text
        $stderr.puts("[ljack rewrite] #{text.inspect} => #{final_text.inspect}")
      end

      final_text
    end

    def shutdown
      @onnx_worker&.shutdown
    end

    private

    def structural_markdown_line?(text)
      stripped = text.strip
      return true if stripped.match?(HORIZONTAL_RULE_RE)
      return true if stripped.match?(TABLE_ROW_RE)
      return true if stripped.count("|") >= 2

      false
    end

    def generate_candidate(masked)
      if @rewriter
        @rewriter.call(masked)
      elsif @onnx_worker
        @onnx_worker.generate(
          masked,
          max_new_tokens: @config.max_new_tokens,
          repetition_penalty: @config.repetition_penalty,
          min_copy_margin: @config.min_copy_margin
        )
      else
        masked
      end
    end

    # Guards against Seq2Seq models corrupting/dropping placeholders, ASCII tech terms,
    # numbers, negation polarity, or producing severely truncated / runaway outputs.
    def valid_onnx_output?(candidate, masked, placeholders)
      return false if candidate.nil? || candidate.strip.empty?

      placeholders.each_index do |idx|
        token = "#{Text::Masker::PLACEHOLDER_PREFIX}#{idx}#{Text::Masker::PLACEHOLDER_SUFFIX}"
        return false unless candidate.include?(token)
      end

      clean_masked = strip_placeholders(masked, placeholders)
      clean_candidate = strip_placeholders(candidate, placeholders)

      # Preserve ASCII technical identifiers exactly (catches CSS->CSSS, Docker->Devcker, etc.)
      return false unless clean_masked.scan(ASCII_TERM_RE) == clean_candidate.scan(ASCII_TERM_RE)

      # Preserve numeric literals (32px, 404, 3.14, 10, etc.)
      return false unless clean_masked.scan(NUMBER_RE) == clean_candidate.scan(NUMBER_RE)

      # Preserve negation / polarity so meaning is not inverted
      return false unless clean_masked.match?(NEGATION_RE) == clean_candidate.match?(NEGATION_RE)

      # Preserve request & question speech-act mood (e.g. 「〜ください」 must not turn into 「〜ことがあります」)
      return false if clean_masked.match?(REQUEST_ENDING_RE) && !clean_candidate.match?(REQUEST_ENDING_RE)
      return false if clean_masked.match?(QUESTION_ENDING_RE) && !clean_candidate.match?(QUESTION_ENDING_RE)

      # Preserve Markdown link/emphasis/quote delimiters so brackets & bold never break
      return false unless markdown_delimiters_preserved?(clean_masked, clean_candidate)

      # Reject newly introduced stutter / phrase repetition (e.g. 「ことがあることが」「ですです」)
      return false if has_new_stutter?(clean_candidate, clean_masked)

      # Reject degenerate empty/severe-truncation or runaway outputs
      return false if masked.length >= 12 && candidate.length < (masked.length * 0.3)
      return false if candidate.length > (masked.length * 2.5 + 32)

      # Reject hallucinated drift whose character overlap with source is too low
      return false if clean_masked.length >= 12 && char_precision(clean_candidate, clean_masked) < 0.50

      true
    end

    def markdown_delimiters_preserved?(source, candidate)
      return false unless source.count("[") == candidate.count("[")
      return false unless source.count("]") == candidate.count("]")
      return false unless source.count('"') == candidate.count('"')
      return false unless source.scan("**").length == candidate.scan("**").length

      true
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
  end
end
