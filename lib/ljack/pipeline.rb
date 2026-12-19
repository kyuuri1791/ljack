# frozen_string_literal: true

require_relative "ractor_pool"
require_relative "text/masker"
require_relative "text/rule_naturalizer"

module Ljack
  # End-to-end text transformation pipeline combining:
  #   1. RactorPool (when ractor_workers >= 1) or direct Main-Ractor execution (--workers 0):
  #      Pure Ruby placeholder masking + optional rule-based naturalization
  #   2. Onnx::InferenceWorker: Optional Pure Ruby ONNX Seq2Seq autoregressive decoding
  #   3. Post-ONNX rule polish + placeholder restoration
  class Pipeline
    attr_reader :config, :ractor_pool, :onnx_worker

    def initialize(config)
      @config = config
      @ractor_pool = config.ractor_workers.to_i > 0 ? RactorPool.new(size: config.ractor_workers.to_i) : nil
      @onnx_worker = nil

      if config.enable_onnx && config.model_dir
        require_relative "onnx/inference_worker"
        @onnx_worker = Onnx::InferenceWorker.new(
          config.model_dir,
          intra_op_num_threads: config.onnx_intra_op_threads
        )
      end
    end

    MARKDOWN_PREFIX_RE = /\A([ \t]*(?:\#{1,6}[ \t]+|[-*+][ \t]+|\d+\.[ \t]+|>[ \t]+))/
    HEADING_PREFIX_RE = /\A[ \t]*\#{1,6}[ \t]+/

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

      # Stage 1 (RactorPool or direct): Mask inline code / URLs and optionally apply rule naturalizer
      masked, placeholders = run_preprocess(body, apply_rules: @config.enable_rules)

      # Stage 2 (ONNX Seq2Seq Pure Ruby loop, optional): Rewrite masked prose (skip headings)
      rewritten =
        if @onnx_worker && !is_heading
          candidate = @onnx_worker.generate(
            masked,
            max_new_tokens: @config.max_new_tokens,
            repetition_penalty: @config.repetition_penalty
          )
          if valid_onnx_output?(candidate, masked, placeholders)
            candidate
          else
            masked
          end
        else
          masked
        end

      # Stage 3 (RactorPool or direct): Optional post-ONNX rule polish + restore inline code / URLs
      restored_body = run_postprocess(
        rewritten,
        placeholders,
        apply_rules: @config.enable_rules && !@onnx_worker.nil? && !is_heading
      )
      final_text = "#{md_prefix}#{restored_body}"

      if @config.log_rewrites && final_text != text
        $stderr.puts("[ljack rewrite] #{text.inspect} => #{final_text.inspect}")
      end

      final_text
    end

    def shutdown
      @onnx_worker&.shutdown
      @ractor_pool&.shutdown
    end

    private

    def run_preprocess(text, apply_rules:)
      if @ractor_pool
        @ractor_pool.preprocess(text, apply_rules: apply_rules)
      else
        masked, placeholders = Text::Masker.mask(text)
        masked = Text::RuleNaturalizer.call(masked) if apply_rules
        [masked, placeholders]
      end
    end

    def run_postprocess(text, placeholders, apply_rules:)
      if @ractor_pool
        @ractor_pool.postprocess(text, placeholders, apply_rules: apply_rules)
      else
        out = apply_rules ? Text::RuleNaturalizer.call(text) : text
        Text::Masker.unmask(out, placeholders)
      end
    end

    NEGATION_RE = /(?:ない|ません|なく|せず|ずに|禁止|不可|不要|非対応|無効|できません|できない|ありません)/
    NUMBER_RE = /\d+(?:\.\d+)?/
    ASCII_TERM_RE = /[A-Za-z][A-Za-z0-9_.\-]{1,}/

    # Guards against Seq2Seq models corrupting/dropping placeholders, ASCII tech terms,
    # numbers, negation polarity, or producing severely truncated / runaway outputs.
    def valid_onnx_output?(candidate, masked, placeholders)
      return false if candidate.nil? || candidate.strip.empty?

      placeholders.each_index do |idx|
        token = "#{Text::Masker::PLACEHOLDER_PREFIX}#{idx}#{Text::Masker::PLACEHOLDER_SUFFIX}"
        return false unless candidate.include?(token)
      end

      # Strip placeholders before checking numbers & ASCII identifiers so placeholder indices
      # (__LJACK_PH_0__) don't interfere with numeric/identifier checks.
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
