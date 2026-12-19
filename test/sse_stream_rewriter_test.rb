# frozen_string_literal: true

require_relative "test_helper"

class SseStreamRewriterTest < Minitest::Test
  def sse(event_name, payload)
    "event: #{event_name}\ndata: #{JSON.generate(payload)}\n\n"
  end

  def collect_text_deltas(raw_sse)
    parser = Ljack::Sse::Parser.new
    events = parser.feed(raw_sse) + parser.flush
    events.filter_map do |ev|
      next unless ev.event == "content_block_delta"

      data = JSON.parse(ev.data)
      data.dig("delta", "text") if data.dig("delta", "type") == "text_delta"
    end
  end

  def test_buffers_split_chunks_until_sentence_delimiter_and_rewrites
    rewriter = Ljack::Sse::StreamRewriter.new(
      transformer: ->(s) { Ljack::Text::RuleNaturalizer.call(s) }
    )

    chunks = [
      sse("content_block_start", { "type" => "content_block_start", "index" => 0, "content_block" => { "type" => "text", "text" => "" } }),
      sse("content_block_delta", { "type" => "content_block_delta", "index" => 0, "delta" => { "type" => "text_delta", "text" => "重要な点として、この機能を" } }),
      sse("content_block_delta", { "type" => "content_block_delta", "index" => 0, "delta" => { "type" => "text_delta", "text" => "使用することが" } }),
      sse("content_block_delta", { "type" => "content_block_delta", "index" => 0, "delta" => { "type" => "text_delta", "text" => "できます。" } }),
      sse("content_block_stop", { "type" => "content_block_stop", "index" => 0 })
    ]

    # Before the period arrives, prose should stay buffered
    out0 = rewriter.feed(chunks[0])
    out1 = rewriter.feed(chunks[1])
    out2 = rewriter.feed(chunks[2])
    assert_equal "", out1
    assert_equal "", out2

    # Once period arrives, full sentence is transformed and emitted
    out3 = rewriter.feed(chunks[3])
    out4 = rewriter.feed(chunks[4]) + rewriter.finish

    deltas = collect_text_deltas(out0 + out1 + out2 + out3 + out4)
    assert_equal ["この機能を使えます。"], deltas
  end

  def test_bypasses_fenced_code_blocks_and_tool_use
    rewriter = Ljack::Sse::StreamRewriter.new(
      transformer: ->(s) { Ljack::Text::RuleNaturalizer.call(s) }
    )

    raw_stream = +""
    raw_stream << sse("content_block_start", { "type" => "content_block_start", "index" => 0, "content_block" => { "type" => "text", "text" => "" } })
    raw_stream << sse("content_block_delta", { "type" => "content_block_delta", "index" => 0, "delta" => { "type" => "text_delta", "text" => "以下を実行することができます。\n```ruby\n# することができます should stay verbatim\nputs 'ok'\n```\n以上で確認することができます。" } })
    raw_stream << sse("content_block_stop", { "type" => "content_block_stop", "index" => 0 })
    raw_stream << sse("content_block_start", { "type" => "content_block_start", "index" => 1, "content_block" => { "type" => "tool_use", "id" => "toolu_1", "name" => "bash", "input" => {} } })
    raw_stream << sse("content_block_delta", { "type" => "content_block_delta", "index" => 1, "delta" => { "type" => "input_json_delta", "partial_json" => "{\"cmd\":\"echo することができます\"}" } })
    raw_stream << sse("content_block_stop", { "type" => "content_block_stop", "index" => 1 })

    # Feed in small arbitrary byte chunks to test multi-byte / SSE boundary resilience
    output = +""
    raw_stream.bytes.each_slice(23) do |slice|
      output << rewriter.feed(slice.pack("C*"))
    end
    output << rewriter.finish

    text_joined = collect_text_deltas(output).join
    assert_includes text_joined, "以下を実行できます。\n"
    assert_includes text_joined, "# することができます should stay verbatim"
    assert_includes text_joined, "以上で確認できます。"

    parser = Ljack::Sse::Parser.new
    tool_deltas = (parser.feed(output) + parser.flush).filter_map do |ev|
      next unless ev.event == "content_block_delta"

      data = JSON.parse(ev.data)
      data.dig("delta", "partial_json") if data.dig("delta", "type") == "input_json_delta"
    end
    assert_equal ['{"cmd":"echo することができます"}'], tool_deltas
  end
end
