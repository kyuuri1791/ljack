# frozen_string_literal: true

module Ljack
  module Text
    # Masks inline code (`...`) and URLs before text rewriting so neither
    # formatting cleanup nor local LLMs corrupt code or URLs.
    module Masker
      INLINE_CODE_RE = /`+[^`]+`+/.freeze
      URL_RE = %r{https?://[^\s\)\]>」』】]+}.freeze
      BOLD_RE = /\*\*(?!\s)([^*\n]+?)(?<!\s)\*\*/.freeze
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

      def strip_bold_masked(masked_text)
        return masked_text unless masked_text.include?("**")

        masked_text.gsub(BOLD_RE, '\1')
      end

      def strip_bold(text)
        return text if text.nil? || !text.include?("**")

        masked, placeholders = mask(text)
        unmask(strip_bold_masked(masked), placeholders)
      end
    end
  end
end
