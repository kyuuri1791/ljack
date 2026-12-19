# frozen_string_literal: true

require_relative "text/masker"
require_relative "text/rule_naturalizer"

module Ljack
  # End-to-end text transformation pipeline combining:
  #   1. Markdown structural prefix preservation + inline code / URL masking + rule naturalization
  #   2. Optional Pure Ruby ONNX Seq2Seq autoregressive decoding (via GVL-releasing InferenceWorker)
  #   3. Output integrity guards (placeholders, ASCII tech terms, numbers, negation polarity) + restore
  class Pipeline
    MARKDOWN_PREFIX_RE = /\A([ \t]*(?:\#{1,6}[ \t]+|[-*+][ \t]+|\d+\.[ \t]+|>[ \t]+))/
    HEADING_PREFIX_RE = /\A[ \t]*\#{1,6}[ \t]+/
    NEGATION_RE = /(?:ない|ません|なく|せず|ずに|禁止|不可|不要|非対応|無効|できません|できない|ありません)/
    NUMBER_RE = /\d+(?:\.\d+)?/
    ASCII_TERM_RE = /[A-Za-z][A-Za-z0-9_.\-]{1,}/

    attr_reader :config, :onnx_worker

    def initialize(config)
      @config = config
      @onnx_worker = nil

      if config.enable_onnx && config.model_dir
        require_relative "onnx/inference_worker"
        @onnx_worker = Onnx::InferenceWorker.new(
          config.model_dir,
          intra_op_num_threads: config.onnx_intra_op_threads
        )
      end
    end

    def transform(text)
      return text if text.nil? || text.strip.empty?

      # Preserve Markdown structural prefixes (headings, bullets, blockquotes) verbatim
      md_prefix = ""
      body = text
      if text =~ MARKDOWN_PREFIX_RE
        md_prefix = Regexp.last_match(1)
        body = text[md_prefix.length..]
        return text if body.strip.empty?
      end

      is_heading = md_prefix.match?(HEADING_PREFIX_RE)

      # Stage 1: Mask inline code / URLs and optionally apply rule naturalizer
      masked, placeholders = Text::Masker.mask(body)
      masked = Text::RuleNaturalizer.call(masked) if @config.enable_rules

      # Stage 2 (optional ONNX Seq2Seq Pure Ruby loop): Rewrite masked prose (skip headings)
      rewritten =
        if @onnx_worker && !is_heading
          candidate = @onnx_worker.generate(
            masked,
            max_new_tokens: @config.max_new_tokens,
            repetition_penalty: @config.repetition_penalty
          )
          valid_onnx_output?(candidate, masked, placeholders) ? candidate : masked
        else
          masked
        end

      # Stage 3: Optional post-ONNX rule polish + restore inline code / URLs
      polished = (@config.enable_rules && !@onnx_worker.nil? && !is_heading) ? Text::RuleNaturalizer.call(rewritten) : rewritten
      restored_body = Text::Masker.unmask(polished, placeholders)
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

      # Preserve ASCII technical identifiers (CSS, HTML, Docker, JavaScript, Web, flexbox, etc.)
      clean_masked.scan(ASCII_TERM_RE).uniq.each do |term|
        return false unless clean_candidate.include?(term)
      end

      # Preserve numeric literals (32px, 404, 3.14, 10, etc.)
      return false unless clean_masked.scan(NUMBER_RE) == clean_candidate.scan(NUMBER_RE)

      # Preserve negation / polarity so meaning is not inverted
      return false unless clean_masked.match?(NEGATION_RE) == clean_candidate.match?(NEGATION_RE)

      # Reject degenerate empty/severe-truncation or runaway outputs
      return false if masked.length >= 12 && candidate.length < (masked.length * 0.3)
      return false if candidate.length > (masked.length * 2.5 + 32)

      true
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
