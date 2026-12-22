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

  def stub_transformer
    ->(s) { s.sub(/\A重要な点として、/, "").gsub("を使用することができます", "を使えます").gsub("することができます", "できます") }
  end

  def test_buffers_split_chunks_until_sentence_delimiter_and_rewrites
    rewriter = Ljack::Sse::StreamRewriter.new(transformer: stub_transformer)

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
    rewriter = Ljack::Sse::StreamRewriter.new(transformer: stub_transformer)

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

  def test_bypasses_indented_tilde_and_four_backtick_code_fences
    rewriter = Ljack::Sse::StreamRewriter.new(transformer: stub_transformer)

    markdown = <<~MD
      - リスト内でも使用することができます。
        ```ruby
        # indented することができます must stay verbatim
        ```
      ~~~bash
      # tilde することができます must stay verbatim
      ~~~
      ````markdown
      ```ruby
      # nested 4-backtick することができます must stay verbatim
      ```
      ````
      フェンス外は確認することができます。
    MD

    raw_stream = +""
    raw_stream << sse("content_block_start", { "type" => "content_block_start", "index" => 0, "content_block" => { "type" => "text", "text" => "" } })
    raw_stream << sse("content_block_delta", { "type" => "content_block_delta", "index" => 0, "delta" => { "type" => "text_delta", "text" => markdown } })
    raw_stream << sse("content_block_stop", { "type" => "content_block_stop", "index" => 0 })

    output = +""
    raw_stream.bytes.each_slice(19) { |slice| output << rewriter.feed(slice.pack("C*")) }
    output << rewriter.finish

    text = collect_text_deltas(output).join
    assert_includes text, "- リスト内でも使用できます。\n"
    assert_includes text, "# indented することができます must stay verbatim"
    assert_includes text, "# tilde することができます must stay verbatim"
    assert_includes text, "# nested 4-backtick することができます must stay verbatim"
    assert_includes text, "フェンス外は確認できます。\n"
  end

  def test_inline_triple_backticks_do_not_start_code_fence
    rewriter = Ljack::Sse::StreamRewriter.new(transformer: stub_transformer)

    markdown = "```inline``` を使用することができます。\n次の行も確認することができます。\n"
    raw_stream = +""
    raw_stream << sse("content_block_start", { "type" => "content_block_start", "index" => 0, "content_block" => { "type" => "text", "text" => "" } })
    raw_stream << sse("content_block_delta", { "type" => "content_block_delta", "index" => 0, "delta" => { "type" => "text_delta", "text" => markdown } })
    raw_stream << sse("content_block_stop", { "type" => "content_block_stop", "index" => 0 })

    output = rewriter.feed(raw_stream) + rewriter.finish
    text = collect_text_deltas(output).join
    assert_includes text, "```inline``` を使えます。\n"
    assert_includes text, "次の行も確認できます。\n"
  end

  def test_bypasses_markdown_table_rows_even_with_periods_in_cells
    rewriter = Ljack::Sse::StreamRewriter.new(transformer: stub_transformer)

    markdown = <<~MD
      以下を使用することができます。
      | 言語 | 役割 | 例 |
      |---|---|---|
      | HTML | 中身と構造。使用することができます | 「これは見出し」 |
      | CSS | 見た目 | 「見出しは赤で大きく」 |
      表の後も確認することができます。
    MD

    raw_stream = +""
    raw_stream << sse("content_block_start", { "type" => "content_block_start", "index" => 0, "content_block" => { "type" => "text", "text" => "" } })
    raw_stream << sse("content_block_delta", { "type" => "content_block_delta", "index" => 0, "delta" => { "type" => "text_delta", "text" => markdown } })
    raw_stream << sse("content_block_stop", { "type" => "content_block_stop", "index" => 0 })

    output = +""
    raw_stream.bytes.each_slice(17) { |slice| output << rewriter.feed(slice.pack("C*")) }
    output << rewriter.finish

    text = collect_text_deltas(output).join
    assert_includes text, "以下を使えます。\n"
    assert_includes text, "| 言語 | 役割 | 例 |\n"
    assert_includes text, "|---|---|---|\n"
    assert_includes text, "| HTML | 中身と構造。使用することができます | 「これは見出し」 |\n"
    assert_includes text, "| CSS | 見た目 | 「見出しは赤で大きく」 |\n"
    assert_includes text, "表の後も確認できます。\n"
  end

  def test_passes_sliding_context_and_resets_on_blank_line
    received = []
    ctx_transformer = lambda do |s, context: nil|
      received << [s, context]
      s.sub("を使用することができます", "を使えます")
    end
    rewriter = Ljack::Sse::StreamRewriter.new(transformer: ctx_transformer, context_sentences: 2)

    markdown = "1文目を使用することができます。2文目です。3文目です。\n\n別段落の1文目です。"
    raw_stream = +""
    raw_stream << sse("content_block_start", { "type" => "content_block_start", "index" => 0, "content_block" => { "type" => "text", "text" => "" } })
    raw_stream << sse("content_block_delta", { "type" => "content_block_delta", "index" => 0, "delta" => { "type" => "text_delta", "text" => markdown } })
    raw_stream << sse("content_block_stop", { "type" => "content_block_stop", "index" => 0 })

    rewriter.feed(raw_stream)
    rewriter.finish

    assert_equal ["1文目を使用することができます。", nil], received[0]
    assert_equal ["2文目です。", ["1文目を使えます。"]], received[1]
    assert_equal ["3文目です。", ["1文目を使えます。", "2文目です。"]], received[2]
    assert_equal ["別段落の1文目です。", nil], received[3]
  end
end
