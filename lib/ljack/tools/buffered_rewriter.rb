# frozen_string_literal: true

require "json"
require_relative "policy"
require_relative "bash_rewriter"
require_relative "json_stream_rewriter"
require_relative "../markdown/stream_rewriter"

module Ljack
  module Tools
    # Handles `tool_use` blocks that require path/command inspection (`Write`, `Edit`,
    # `MultiEdit`, `Bash`):
    # - Immediately aborts to zero-latency passthrough when `file_path` is non-Markdown.
    # - Immediately switches `.md` `Write` to real-time `JsonStreamRewriter` once `file_path`
    #   is confirmed as Markdown (falling back to whole-object rewrite if `content` came first).
    # - Buffers `.md` `Edit`/`MultiEdit` to inspect the local file's code-fence state at `old_string`.
    class BufferedRewriter
      MAX_BUFFER_BYTES = 256 * 1024
      MAX_LOCAL_FILE_BYTES = 2 * 1024 * 1024
      EARLY_FILE_PATH_RE = /"(?:file_path|path)"\s*:\s*"((?:[^"\\]|\\.)*)"/

      def initialize(mode:, markdown_rewriter_factory:)
        @mode = mode
        @markdown_rewriter_factory = markdown_rewriter_factory
        @buffer = +""
        @saw_delta = false
        @passthrough = false
        @stream_delegate = nil
      end

      # Feeds a `partial_json` string chunk.
      # Returns either `nil` (still buffering) or a String of JSON bytes to emit immediately.
      def feed(partial_json)
        return nil if partial_json.nil? || partial_json.empty?

        @saw_delta = true
        return partial_json if @passthrough
        return @stream_delegate.feed(partial_json) if @stream_delegate

        @buffer << partial_json

        if @buffer.bytesize > MAX_BUFFER_BYTES
          return switch_to_passthrough!
        end

        if @mode == :buffered_write || @mode == :buffered_edit
          detected = detect_early_file_path
          if detected == :non_markdown
            return switch_to_passthrough!
          elsif detected == :markdown && @mode == :buffered_write
            return switch_to_streaming_write!
          end
        end

        nil
      end

      # Called at `content_block_stop`. Returns final JSON string to emit as `input_json_delta`,
      # or `nil` if nothing remains buffered.
      def finish
        if @stream_delegate
          tail = @stream_delegate.finish
          @stream_delegate = nil
          return tail.empty? ? nil : tail
        end

        return nil if @passthrough || !@saw_delta || @buffer.empty?

        raw = @buffer.dup
        @buffer.clear

        parsed = JSON.parse(raw)
        return raw unless parsed.is_a?(Hash)

        rewritten_hash = case @mode
                         when :buffered_write
                           rewrite_write_input(parsed)
                         when :buffered_edit
                           rewrite_edit_input(parsed)
                         when :buffered_bash
                           BashRewriter.rewrite_input(parsed) { |text| rewrite_markdown(text) }
                         else
                           parsed
                         end

        rewritten_hash == parsed ? raw : JSON.generate(rewritten_hash)
      rescue JSON::ParserError
        raw
      end

      private

      def switch_to_passthrough!
        @passthrough = true
        flushed = @buffer.dup
        @buffer.clear
        flushed
      end

      def switch_to_streaming_write!
        @stream_delegate = JsonStreamRewriter.new(
          field_strategy: lambda { |path, _obs|
            path.length == 1 && %w[content file_text text].include?(path[0]) ? :markdown : :passthrough
          },
          markdown_rewriter_factory: @markdown_rewriter_factory
        )
        pending = @buffer.dup
        @buffer.clear
        emitted = @stream_delegate.feed(pending)
        emitted.empty? ? nil : emitted
      end

      def detect_early_file_path
        m = @buffer.match(EARLY_FILE_PATH_RE)
        return nil unless m

        unescaped_path = JSON.parse("\"#{m[1]}\"")
        Policy.markdown_path?(unescaped_path) ? :markdown : :non_markdown
      rescue JSON::ParserError
        nil
      end

      def rewrite_write_input(parsed)
        path = parsed["file_path"] || parsed["path"]
        return parsed unless Policy.markdown_path?(path)

        updated = parsed.dup
        %w[content file_text text].each do |key|
          if updated[key].is_a?(String) && !updated[key].empty?
            updated[key] = rewrite_markdown(updated[key])
          end
        end
        updated
      end

      def rewrite_edit_input(parsed)
        path = parsed["file_path"] || parsed["path"]
        return parsed unless Policy.markdown_path?(path)

        disk_content = read_local_file(path)
        updated = parsed.dup

        if updated["new_string"].is_a?(String) && !updated["new_string"].empty?
          initial_fence = disk_content ? Markdown::StreamRewriter.fence_state_at(disk_content, updated["old_string"].to_s) : nil
          updated["new_string"] = rewrite_markdown(updated["new_string"], initial_fence: initial_fence)
        end

        if updated["edits"].is_a?(Array)
          virtual_doc = disk_content
          updated["edits"] = updated["edits"].map do |edit|
            next edit unless edit.is_a?(Hash) && edit["new_string"].is_a?(String) && !edit["new_string"].empty?

            old_str = edit["old_string"].to_s
            initial_fence = virtual_doc ? Markdown::StreamRewriter.fence_state_at(virtual_doc, old_str) : nil
            new_str = rewrite_markdown(edit["new_string"], initial_fence: initial_fence)
            virtual_doc = virtual_doc.sub(old_str) { new_str } if virtual_doc && !old_str.empty? && virtual_doc.include?(old_str)
            edit.merge("new_string" => new_str)
          end
        end

        updated
      end

      def rewrite_markdown(text, initial_fence: nil)
        rewriter = @markdown_rewriter_factory.call(initial_fence: initial_fence)
        rewriter.feed(text) + rewriter.finish
      end

      def read_local_file(path)
        return nil unless path.is_a?(String) && !path.empty?

        expanded = File.expand_path(path)
        return nil unless File.file?(expanded) && File.readable?(expanded)
        return nil if File.size(expanded) > MAX_LOCAL_FILE_BYTES

        File.read(expanded, encoding: "UTF-8", invalid: :replace, undef: :replace)
      rescue StandardError
        nil
      end
    end
  end
end
