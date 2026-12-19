# frozen_string_literal: true

require_relative "ractor_pool"
require_relative "onnx/inference_worker"

module Ljack
  # End-to-end text transformation pipeline combining:
  #   1. RactorPool: Pure Ruby placeholder masking + optional rule-based naturalization
  #   2. Onnx::InferenceWorker: Optional Pure Ruby ONNX Seq2Seq autoregressive decoding
  #   3. RactorPool: Placeholder restoration
  class Pipeline
    attr_reader :config, :ractor_pool, :onnx_worker

    def initialize(config)
      @config = config
      @ractor_pool = RactorPool.new(size: config.ractor_workers)
      @onnx_worker = nil

      if config.enable_onnx && config.model_dir
        # Offload logit argmax to RactorPool only for larger vocabularies (>= 8192)
        # where parallel/isolated Ruby array scan outweighs IPC copy cost.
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

      # Stage 1 (Ractor): Mask inline code / URLs and optionally apply rule naturalizer
      masked, placeholders = @ractor_pool.preprocess(body, apply_rules: @config.enable_rules)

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

      # Stage 3 (Ractor): Optional post-ONNX rule polish + restore inline code / URLs
      restored_body = @ractor_pool.postprocess(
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
      @ractor_pool.shutdown
    end

    private

    # Guards against Seq2Seq models corrupting/dropping placeholders, ASCII tech terms,
    # or producing severely truncated / runaway outputs.
    def valid_onnx_output?(candidate, masked, placeholders)
      return false if candidate.nil? || candidate.strip.empty?

      placeholders.each_index do |idx|
        token = "#{Text::Masker::PLACEHOLDER_PREFIX}#{idx}#{Text::Masker::PLACEHOLDER_SUFFIX}"
        return false unless candidate.include?(token)
      end

      # Preserve ASCII technical identifiers (CSS, HTML, Docker, JavaScript, Web, flexbox, etc.)
      masked.scan(/[A-Za-z][A-Za-z0-9_.\-]{1,}/).uniq.each do |term|
        next if term.start_with?(Text::Masker::PLACEHOLDER_PREFIX)
        return false unless candidate.include?(term)
      end

      # Reject degenerate empty/severe-truncation or runaway outputs
      return false if masked.length >= 12 && candidate.length < (masked.length * 0.3)
      return false if candidate.length > (masked.length * 2.5 + 32)

      true
    end
  end
end
