# frozen_string_literal: true

module Ljack
  module Text
    # Masks inline code (`...`), URLs, and Markdown links before text rewriting
    # so neither rules nor ONNX Seq2Seq models corrupt code or URLs.
    # Pure Ruby & Ractor-safe (all constants frozen/shareable).
    module Masker
      INLINE_CODE_RE = /`+[^`]+`+/.freeze
      URL_RE = %r{https?://[^\s\)\]>」』】]+}.freeze
      PLACEHOLDER_PREFIX = "__LJACK_PH_"
      PLACEHOLDER_SUFFIX = "__"

      module_function

      def mask(text)
        placeholders = []
        masked = text.gsub(INLINE_CODE_RE) do |match|
          idx = placeholders.length
          placeholders << match
          "#{PLACEHOLDER_PREFIX}#{idx}#{PLACEHOLDER_SUFFIX}"
        end

        masked = masked.gsub(URL_RE) do |match|
          idx = placeholders.length
          placeholders << match
          "#{PLACEHOLDER_PREFIX}#{idx}#{PLACEHOLDER_SUFFIX}"
        end

        [masked, placeholders]
      end

      def unmask(text, placeholders)
        return text if placeholders.nil? || placeholders.empty?

        restored = text.dup
        placeholders.each_with_index do |original, idx|
          token = "#{PLACEHOLDER_PREFIX}#{idx}#{PLACEHOLDER_SUFFIX}"
          # Block form prevents String#gsub from interpreting \0, \\, \& in `original`
          restored.gsub!(token) { original }
        end
        restored
      end
    end
  end
end
