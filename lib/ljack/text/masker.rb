# frozen_string_literal: true

module Ljack
  module Text
    # Masks inline code (`...`) and URLs before text rewriting so local LLMs
    # do not corrupt code or URLs.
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
