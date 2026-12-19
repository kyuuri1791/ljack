# frozen_string_literal: true

module Ljack
  module Sse
    Event = Struct.new(:event, :data, :id, :retry_ms, :raw, keyword_init: true) do
      def serialize
        lines = []
        lines << "event: #{event}" if event
        lines << "id: #{id}" if id
        lines << "retry: #{retry_ms}" if retry_ms
        if data
          data.to_s.split("\n", -1).each do |line|
            lines << "data: #{line}"
          end
        end
        "#{lines.join("\n")}\n\n"
      end
    end

    # Incremental Server-Sent Events (SSE) parser.
    # Feeds arbitrary binary/UTF-8 HTTP chunks and yields complete Event structs.
    class Parser
      def initialize
        @buffer = +"".b
      end

      def feed(chunk)
        return [] if chunk.nil? || chunk.empty?

        @buffer << chunk.b
        events = []

        while (split_idx = find_event_boundary(@buffer))
          raw_bytes = @buffer.byteslice(0, split_idx)
          delimiter_len = @buffer.byteslice(split_idx, 4).start_with?("\r\n\r\n") ? 4 : 2
          @buffer = @buffer.byteslice(split_idx + delimiter_len, @buffer.bytesize - split_idx - delimiter_len) || +"".b

          event = parse_block(raw_bytes)
          events << event if event
        end

        events
      end

      def flush
        return [] if @buffer.empty?

        raw_bytes = @buffer
        @buffer = +"".b
        event = parse_block(raw_bytes)
        event ? [event] : []
      end

      private

      def find_event_boundary(buf)
        lf = buf.index("\n\n")
        crlf = buf.index("\r\n\r\n")
        if lf && crlf
          lf < crlf ? lf : crlf
        else
          lf || crlf
        end
      end

      def parse_block(raw_bytes)
        text = raw_bytes.dup.force_encoding(Encoding::UTF_8)
        text = text.scrub unless text.valid_encoding?

        event_name = nil
        data_lines = []
        id = nil
        retry_ms = nil

        text.split(/\r?\n/, -1).each do |line|
          next if line.empty? || line.start_with?(":")

          colon = line.index(":")
          if colon
            field = line[0...colon]
            value = line[(colon + 1)..]
            value = value[1..] if value.start_with?(" ")
          else
            field = line
            value = ""
          end

          case field
          when "event"
            event_name = value
          when "data"
            data_lines << value
          when "id"
            id = value
          when "retry"
            retry_ms = value.to_i
          end
        end

        return nil if event_name.nil? && data_lines.empty? && id.nil?

        Event.new(
          event: event_name,
          data: data_lines.join("\n"),
          id: id,
          retry_ms: retry_ms,
          raw: "#{text}\n\n"
        )
      end
    end
  end
end
