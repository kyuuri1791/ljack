# frozen_string_literal: true

require "spec_helper"

RSpec.describe Ljack::Sse::StreamRewriter do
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

  it "buffers split chunks until sentence delimiter and rewrites" do
    rewriter = described_class.new(transformer: stub_transformer)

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
    expect(out1).to eq("")
    expect(out2).to eq("")

    # Once period arrives, full sentence is transformed and emitted
    out3 = rewriter.feed(chunks[3])
    out4 = rewriter.feed(chunks[4]) + rewriter.finish

    deltas = collect_text_deltas(out0 + out1 + out2 + out3 + out4)
    expect(deltas).to eq(["この機能を使えます。"])
  end

  it "bypasses fenced code blocks and tool_use" do
    rewriter = described_class.new(transformer: stub_transformer)

    raw_stream = +""
    raw_stream << sse("content_block_start", { "type" => "content_block_start", "index" => 0, "content_block" => { "type" => "text", "text" => "" } })
    raw_stream << sse("content_block_delta", { "type" => "content_block_delta", "index" => 0, "delta" => { "type" => "text_delta", "text" => "以下を実行することができます。\n```ruby\n# することができます should stay verbatim\nputs 'ok'\n```\n以上で確認することができます。" } })
    raw_stream << sse("content_block_stop", { "type" => "content_block_stop", "index" => 0 })
    raw_stream << sse("content_block_start", { "type" => "content_block_start", "index" => 1, "content_block" => { "type" => "tool_use", "id" => "toolu_1", "name" => "bash", "input" => {} } })
    raw_stream << sse("content_block_delta", { "type" => "content_block_delta", "index" => 1, "delta" => { "type" => "input_json_delta", "partial_json" => '{"cmd":"echo することができます"}' } })
    raw_stream << sse("content_block_stop", { "type" => "content_block_stop", "index" => 1 })

    # Feed in small arbitrary byte chunks to test multi-byte / SSE boundary resilience
    output = +""
    raw_stream.bytes.each_slice(23) do |slice|
      output << rewriter.feed(slice.pack("C*"))
    end
    output << rewriter.finish

    text_joined = collect_text_deltas(output).join
    expect(text_joined).to include("以下を実行できます。\n")
    expect(text_joined).to include("# することができます should stay verbatim")
    expect(text_joined).to include("以上で確認できます。")

    parser = Ljack::Sse::Parser.new
    tool_deltas = (parser.feed(output) + parser.flush).filter_map do |ev|
      next unless ev.event == "content_block_delta"

      data = JSON.parse(ev.data)
      data.dig("delta", "partial_json") if data.dig("delta", "type") == "input_json_delta"
    end
    expect(tool_deltas).to eq(['{"cmd":"echo することができます"}'])
  end

  it "bypasses indented, tilde, and four-backtick code fences" do
    rewriter = described_class.new(transformer: stub_transformer)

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
    expect(text).to include("- リスト内でも使用できます。\n")
    expect(text).to include("# indented することができます must stay verbatim")
    expect(text).to include("# tilde することができます must stay verbatim")
    expect(text).to include("# nested 4-backtick することができます must stay verbatim")
    expect(text).to include("フェンス外は確認できます。\n")
  end

  it "does not start a code fence on inline triple backticks" do
    rewriter = described_class.new(transformer: stub_transformer)

    markdown = "```inline``` を使用することができます。\n次の行も確認することができます。\n"
    raw_stream = +""
    raw_stream << sse("content_block_start", { "type" => "content_block_start", "index" => 0, "content_block" => { "type" => "text", "text" => "" } })
    raw_stream << sse("content_block_delta", { "type" => "content_block_delta", "index" => 0, "delta" => { "type" => "text_delta", "text" => markdown } })
    raw_stream << sse("content_block_stop", { "type" => "content_block_stop", "index" => 0 })

    output = rewriter.feed(raw_stream) + rewriter.finish
    text = collect_text_deltas(output).join
    expect(text).to include("```inline``` を使えます。\n")
    expect(text).to include("次の行も確認できます。\n")
  end

  it "buffers markdown table rows across cell periods and rewrites cells" do
    pipeline = Ljack::Pipeline.new(Ljack::Config.new, rewriter: stub_transformer)
    rewriter = described_class.new(transformer: pipeline.method(:transform))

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
    expect(text).to include("以下を使えます。\n")
    expect(text).to include("| 言語 | 役割 | 例 |\n")
    expect(text).to include("|---|---|---|\n")
    expect(text).to include("| HTML | 中身と構造。使用できます | 「これは見出し」 |\n")
    expect(text).to include("| CSS | 見た目 | 「見出しは赤で大きく」 |\n")
    expect(text).to include("表の後も確認できます。\n")
  end

  it "passes sliding context and resets on blank line" do
    received = []
    ctx_transformer = lambda do |s, context: nil|
      received << [s, context]
      s.sub("を使用することができます", "を使えます")
    end
    rewriter = described_class.new(transformer: ctx_transformer, context_sentences: 2)

    markdown = "1文目を使用することができます。2文目です。3文目です。\n\n別段落の1文目です。"
    raw_stream = +""
    raw_stream << sse("content_block_start", { "type" => "content_block_start", "index" => 0, "content_block" => { "type" => "text", "text" => "" } })
    raw_stream << sse("content_block_delta", { "type" => "content_block_delta", "index" => 0, "delta" => { "type" => "text_delta", "text" => markdown } })
    raw_stream << sse("content_block_stop", { "type" => "content_block_stop", "index" => 0 })

    rewriter.feed(raw_stream)
    rewriter.finish

    expect(received[0]).to eq(["1文目を使用することができます。", nil])
    expect(received[1]).to eq(["2文目です。", ["1文目を使えます。"]])
    expect(received[2]).to eq(["3文目です。", ["1文目を使えます。", "2文目です。"]])
    expect(received[3]).to eq(["別段落の1文目です。", nil])
  end

  it "does not split sentences on periods inside corner-bracket quotes or inline code" do
    received_segments = []
    pipeline = Ljack::Pipeline.new(
      Ljack::Config.new,
      rewriter: lambda { |s|
        received_segments << s
        s.gsub("使用することができます", "使えます")
      }
    )
    rewriter = described_class.new(transformer: pipeline.method(:transform))

    markdown = "そこで ljack は「。」「！」「？」や `a。b` までをバッファにためて使用することができます。"
    raw_stream = +""
    raw_stream << sse("content_block_start", { "type" => "content_block_start", "index" => 0, "content_block" => { "type" => "text", "text" => "" } })
    raw_stream << sse("content_block_delta", { "type" => "content_block_delta", "index" => 0, "delta" => { "type" => "text_delta", "text" => markdown } })
    raw_stream << sse("content_block_stop", { "type" => "content_block_stop", "index" => 0 })

    output = +""
    raw_stream.bytes.each_slice(11) { |slice| output << rewriter.feed(slice.pack("C*")) }
    output << rewriter.finish

    text = collect_text_deltas(output).join
    expect(text).to eq("そこで ljack は「。」「！」「？」や `a。b` までをバッファにためて使えます。")
    expect(received_segments.length).to eq(1)
  end
end
