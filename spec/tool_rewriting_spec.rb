# frozen_string_literal: true

require "spec_helper"

RSpec.describe "Tool and Markdown stream rewriting" do
  def sse(event_name, payload)
    "event: #{event_name}\ndata: #{JSON.generate(payload)}\n\n"
  end

  def collect_tool_input(raw_sse, block_index = 0)
    parser = Ljack::Sse::Parser.new
    events = parser.feed(raw_sse) + parser.flush
    joined_json = events.filter_map do |ev|
      next unless ev.event == "content_block_delta"

      data = JSON.parse(ev.data)
      next unless data["index"] == block_index

      data.dig("delta", "partial_json") if data.dig("delta", "type") == "input_json_delta"
    end.join
    JSON.parse(joined_json)
  end

  let(:stub_rewriter) do
    lambda do |s, _ctx = nil|
      s.sub(/\A重要な点として、/, "")
       .gsub("を使用することができます", "を使えます")
       .gsub("を行うことができます", "を行えます")
       .gsub("することができます", "できます")
       .gsub("を行う必要があります", "が必要です")
       .gsub("を行う方法", "をする方法")
       .gsub("を行う変更", "をする変更")
       .gsub("を行う処理", "をする処理")
       .gsub("必要な版", "必要なバージョン")
    end
  end

  let(:pipeline) { Ljack::Pipeline.new(Ljack::Config.new, rewriter: stub_rewriter) }
  let(:transformer) { pipeline.method(:transform) }

  describe "MCP tool_use streaming (esa, search bypass, and schema guards)" do
    it "streams and rewrites esa MCP prose, tables, titles, and emojis while preserving code fences, categories, tags, and enums" do
      request_body = JSON.generate(
        "tools" => [
          {
            "name" => "mcp__esa__create_post",
            "input_schema" => {
              "type" => "object",
              "properties" => {
                "name" => { "type" => "string" },
                "category" => { "type" => "string" },
                "tags" => { "type" => "array", "items" => { "type" => "string" } },
                "body_md" => { "type" => "string" },
                "message" => { "type" => "string" },
                "template_kind" => {
                  "type" => "string",
                  "enum" => ["設定を行う必要があります"]
                }
              }
            }
          }
        ]
      )
      policy = Ljack::Tools::Policy.from_request_body(request_body)
      rewriter = Ljack::Sse::StreamRewriter.new(transformer: transformer, tool_policy: policy)

      esa_input = {
        "team_name" => "engineering",
        "name" => "開発/設計/UnicornからPumaへの移行を行う方法",
        "category" => "開発/設計/設定を行う必要があります",
        "tags" => ["Rails", "設定を使用することができます"],
        "template_kind" => "設定を行う必要があります",
        "wip" => true,
        "body_md" => <<~MD,
          ## 概要
          重要な点として、"Puma"を使用することができます。🚀
          | gem | 必要な版 | 説明 |
          |---|---|---|
          | puma | 5.6.9 | 設定を使用することができます |
          ```ruby
          # コード内では使用することができますを保持
          puts "ok"
          ```
        MD
        "message" => "初稿を作成することができます。"
      }

      # Encode emoji as UTF-16 surrogate pair (\uD83D\uDE80) to verify RFC 8259 surrogate decoding
      json_payload = JSON.generate(esa_input).gsub("🚀", '\\uD83D\\uDE80')

      start_ev = sse("content_block_start", {
        "type" => "content_block_start",
        "index" => 0,
        "content_block" => { "type" => "tool_use", "id" => "toolu_esa", "name" => "mcp__esa__create_post", "input" => {} }
      })
      stop_ev = sse("content_block_stop", { "type" => "content_block_stop", "index" => 0 })

      emitted_before_stop = +""
      emitted_before_stop << rewriter.feed(start_ev)

      # Stream partial_json in tiny 13-byte chunks across escape & UTF-8 boundaries
      json_payload.scan(/.{1,13}/m).each do |piece|
        delta_ev = sse("content_block_delta", {
          "type" => "content_block_delta",
          "index" => 0,
          "delta" => { "type" => "input_json_delta", "partial_json" => piece }
        })
        emitted_before_stop << rewriter.feed(delta_ev)
      end

      # Confirm real-time streaming happened BEFORE content_block_stop arrived
      expect(emitted_before_stop).to include("input_json_delta")
      expect(emitted_before_stop).to include("を使えます。")

      full_sse = emitted_before_stop + rewriter.feed(stop_ev) + rewriter.finish
      result = collect_tool_input(full_sse, 0)

      expect(result["team_name"]).to eq("engineering")
      expect(result["name"]).to eq("開発/設計/UnicornからPumaへの移行をする方法")
      expect(result["category"]).to eq("開発/設計/設定を行う必要があります")
      expect(result["tags"]).to eq(["Rails", "設定を使用することができます"])
      expect(result["template_kind"]).to eq("設定を行う必要があります")
      expect(result["wip"]).to be(true)
      expect(result["body_md"]).to include('## 概要')
      expect(result["body_md"]).to include('"Puma"を使えます。🚀')
      expect(result["body_md"]).to include("| gem | 必要なバージョン | 説明 |")
      expect(result["body_md"]).to include("| puma | 5.6.9 | 設定を使えます |")
      expect(result["body_md"]).to include("# コード内では使用することができますを保持")
      expect(result["message"]).to eq("初稿を作成できます。")
    end

    it "bypasses read and search MCP tools so search queries are never mutated" do
      calls = []
      tracking_rewriter = Ljack::Sse::StreamRewriter.new(
        transformer: ->(s, **_kw) { calls << s; "MUTATED" }
      )

      raw_stream = +""
      raw_stream << sse("content_block_start", {
        "type" => "content_block_start",
        "index" => 0,
        "content_block" => { "type" => "tool_use", "id" => "toolu_search", "name" => "mcp__esa__search_posts", "input" => {} }
      })
      raw_stream << sse("content_block_delta", {
        "type" => "content_block_delta",
        "index" => 0,
        "delta" => { "type" => "input_json_delta", "partial_json" => '{"q":"この機能を使用することができます"}' }
      })
      raw_stream << sse("content_block_stop", { "type" => "content_block_stop", "index" => 0 })

      out = tracking_rewriter.feed(raw_stream) + tracking_rewriter.finish
      expect(collect_tool_input(out, 0)).to eq({ "q" => "この機能を使用することができます" })
      expect(calls).to be_empty
    end
  end

  describe "Markdown file Write and Edit vs source code files" do
    it "rewrites .md Write content while passing .rb Write content through untouched" do
      rewriter = Ljack::Sse::StreamRewriter.new(transformer: transformer)

      md_write = {
        "file_path" => "/tmp/design.md",
        "content" => "## 設計\nこの機能を使用することができます。\n```rb\n# を使用することができます\n```\n"
      }
      rb_write = {
        "file_path" => "/tmp/app.rb",
        "content" => "MSG = 'この機能を使用することができます。'\n"
      }

      raw = +""
      raw << sse("content_block_start", { "type" => "content_block_start", "index" => 0, "content_block" => { "type" => "tool_use", "id" => "t1", "name" => "Write", "input" => {} } })
      raw << sse("content_block_delta", { "type" => "content_block_delta", "index" => 0, "delta" => { "type" => "input_json_delta", "partial_json" => JSON.generate(md_write) } })
      raw << sse("content_block_stop", { "type" => "content_block_stop", "index" => 0 })

      raw << sse("content_block_start", { "type" => "content_block_start", "index" => 1, "content_block" => { "type" => "tool_use", "id" => "t2", "name" => "Write", "input" => {} } })
      raw << sse("content_block_delta", { "type" => "content_block_delta", "index" => 1, "delta" => { "type" => "input_json_delta", "partial_json" => JSON.generate(rb_write) } })
      raw << sse("content_block_stop", { "type" => "content_block_stop", "index" => 1 })

      out = rewriter.feed(raw) + rewriter.finish
      md_result = collect_tool_input(out, 0)
      rb_result = collect_tool_input(out, 1)

      expect(md_result["content"]).to eq("## 設計\nこの機能を使えます。\n```rb\n# を使用することができます\n```\n")
      expect(rb_result["content"]).to eq("MSG = 'この機能を使用することができます。'\n")
    end

    it "protects Edit.old_string and detects open code fences in existing .md files on disk" do
      Dir.mktmpdir do |dir|
        md_path = File.join(dir, "README.md")
        File.write(md_path, <<~MD)
          # ガイド

          古い設定を使用することができます。

          ```ruby
          # 古いコメントを使用することができます。
          puts "old"
          ```
        MD

        rewriter = Ljack::Sse::StreamRewriter.new(transformer: transformer)

        # Edit 1: Prose outside code fence -> old_string untouched, new_string naturalized
        prose_edit = {
          "file_path" => md_path,
          "old_string" => "古い設定を使用することができます。",
          "new_string" => "新しい設定を使用することができます。"
        }

        # Edit 2: Inside existing ```ruby fence -> both old_string AND new_string stay verbatim!
        code_edit = {
          "file_path" => md_path,
          "old_string" => "# 古いコメントを使用することができます。\nputs \"old\"",
          "new_string" => "# 新しいコメントを使用することができます。\nputs \"new\""
        }

        raw = +""
        raw << sse("content_block_start", { "type" => "content_block_start", "index" => 0, "content_block" => { "type" => "tool_use", "id" => "e1", "name" => "Edit", "input" => {} } })
        raw << sse("content_block_delta", { "type" => "content_block_delta", "index" => 0, "delta" => { "type" => "input_json_delta", "partial_json" => JSON.generate(prose_edit) } })
        raw << sse("content_block_stop", { "type" => "content_block_stop", "index" => 0 })

        raw << sse("content_block_start", { "type" => "content_block_start", "index" => 1, "content_block" => { "type" => "tool_use", "id" => "e2", "name" => "Edit", "input" => {} } })
        raw << sse("content_block_delta", { "type" => "content_block_delta", "index" => 1, "delta" => { "type" => "input_json_delta", "partial_json" => JSON.generate(code_edit) } })
        raw << sse("content_block_stop", { "type" => "content_block_stop", "index" => 1 })

        out = rewriter.feed(raw) + rewriter.finish
        res1 = collect_tool_input(out, 0)
        res2 = collect_tool_input(out, 1)

        expect(res1["old_string"]).to eq("古い設定を使用することができます。")
        expect(res1["new_string"]).to eq("新しい設定を使えます。")

        expect(res2["old_string"]).to eq("# 古いコメントを使用することができます。\nputs \"old\"")
        expect(res2["new_string"]).to eq("# 新しいコメントを使用することができます。\nputs \"new\"")
      end
    end
  end

  describe "Bash PR / Issue / Commit rewriting vs normal shell commands" do
    it "rewrites gh pr create title and heredoc body while preserving code blocks and normal shell commands" do
      rewriter = Ljack::Sse::StreamRewriter.new(transformer: transformer)

      gh_cmd = <<~BASH.chomp
        gh pr create --title "設定の書き換えを行う変更" --body "$(cat <<'EOF'
        ## 概要
        この機能を使用することができます。

        ```ruby
        # コード内では使用することができますを維持
        ```
        EOF
        )"
      BASH

      bash_pr = {
        "command" => gh_cmd,
        "description" => "PRを作成することができます"
      }
      bash_grep = {
        "command" => 'rg "を使用することができます" lib/'
      }
      bash_commit = {
        "command" => 'git commit -m "設定の書き換えを行う処理を追加"'
      }

      raw = +""
      [bash_pr, bash_grep, bash_commit].each_with_index do |input, idx|
        raw << sse("content_block_start", { "type" => "content_block_start", "index" => idx, "content_block" => { "type" => "tool_use", "id" => "b#{idx}", "name" => "Bash", "input" => {} } })
        raw << sse("content_block_delta", { "type" => "content_block_delta", "index" => idx, "delta" => { "type" => "input_json_delta", "partial_json" => JSON.generate(input) } })
        raw << sse("content_block_stop", { "type" => "content_block_stop", "index" => idx })
      end

      out = rewriter.feed(raw) + rewriter.finish
      pr_res = collect_tool_input(out, 0)
      grep_res = collect_tool_input(out, 1)
      commit_res = collect_tool_input(out, 2)

      expect(pr_res["description"]).to eq("PRを作成できます")
      expect(pr_res["command"]).to include('--title "設定の書き換えをする変更"')
      expect(pr_res["command"]).to include("## 概要\nこの機能を使えます。\n")
      expect(pr_res["command"]).to include("# コード内では使用することができますを維持")

      expect(grep_res["command"]).to eq('rg "を使用することができます" lib/')
      expect(commit_res["command"]).to eq('git commit -m "設定の書き換えをする処理を追加"')
    end
  end

  describe "AskUserQuestion and ExitPlanMode" do
    it "rewrites questions, option descriptions, and plans while preserving AskUserQuestion header chips" do
      rewriter = Ljack::Sse::StreamRewriter.new(transformer: transformer)

      ask_input = {
        "questions" => [
          {
            "header" => "設定を行う必要があります",
            "question" => "どの方式を使用することができますか？",
            "multiSelect" => false,
            "options" => [
              {
                "label" => "方式Aを使用することができます",
                "description" => "安全に移行を行うことができます。"
              }
            ]
          }
        ]
      }
      plan_input = {
        "plan" => "## 計画\n設定を行う必要があります。\n"
      }

      raw = +""
      raw << sse("content_block_start", { "type" => "content_block_start", "index" => 0, "content_block" => { "type" => "tool_use", "id" => "q1", "name" => "AskUserQuestion", "input" => {} } })
      raw << sse("content_block_delta", { "type" => "content_block_delta", "index" => 0, "delta" => { "type" => "input_json_delta", "partial_json" => JSON.generate(ask_input) } })
      raw << sse("content_block_stop", { "type" => "content_block_stop", "index" => 0 })

      raw << sse("content_block_start", { "type" => "content_block_start", "index" => 1, "content_block" => { "type" => "tool_use", "id" => "p1", "name" => "ExitPlanMode", "input" => {} } })
      raw << sse("content_block_delta", { "type" => "content_block_delta", "index" => 1, "delta" => { "type" => "input_json_delta", "partial_json" => JSON.generate(plan_input) } })
      raw << sse("content_block_stop", { "type" => "content_block_stop", "index" => 1 })

      out = rewriter.feed(raw) + rewriter.finish
      ask_res = collect_tool_input(out, 0)
      plan_res = collect_tool_input(out, 1)

      q = ask_res["questions"].first
      expect(q["header"]).to eq("設定を行う必要があります")
      expect(q["question"]).to eq("どの方式を使えますか？")
      expect(q["options"].first["label"]).to eq("方式Aを使えます")
      expect(q["options"].first["description"]).to eq("安全に移行を行えます。")
      expect(plan_res["plan"]).to eq("## 計画\n設定が必要です。\n")
    end

    it "handles Write with reversed key order, single-quoted gh args with apostrophes, and rewrite_tools=false" do
      rewriter = Ljack::Sse::StreamRewriter.new(transformer: transformer)

      # Reversed key order ("content" before "file_path")
      rev_md_json = '{"content":"この機能を使用することができます。","file_path":"/tmp/rev.md"}'
      rev_rb_json = '{"content":"この機能を使用することができます。","file_path":"/tmp/rev.rb"}'

      # Single-quoted gh issue comment containing an ASCII apostrophe + cat <<'EOF' > doc.md
      single_quote_gh = {
        "command" => "gh issue comment 10 --body 'It'\\''s ok: この機能を使用することができます。'"
      }
      cat_md = {
        "command" => "cat <<'EOF' > /tmp/out.md\n設定を行う必要があります。\nEOF"
      }

      raw = +""
      [
        ["Write", rev_md_json],
        ["Write", rev_rb_json],
        ["Bash", JSON.generate(single_quote_gh)],
        ["Bash", JSON.generate(cat_md)]
      ].each_with_index do |(tool_name, json_str), idx|
        raw << sse("content_block_start", { "type" => "content_block_start", "index" => idx, "content_block" => { "type" => "tool_use", "id" => "x#{idx}", "name" => tool_name, "input" => {} } })
        raw << sse("content_block_delta", { "type" => "content_block_delta", "index" => idx, "delta" => { "type" => "input_json_delta", "partial_json" => json_str } })
        raw << sse("content_block_stop", { "type" => "content_block_stop", "index" => idx })
      end

      out = rewriter.feed(raw) + rewriter.finish
      expect(collect_tool_input(out, 0)["content"]).to eq("この機能を使えます。")
      expect(collect_tool_input(out, 1)["content"]).to eq("この機能を使用することができます。")
      expect(collect_tool_input(out, 2)["command"]).to include("この機能を使えます。")
      expect(collect_tool_input(out, 3)["command"]).to eq("cat <<'EOF' > /tmp/out.md\n設定が必要です。\nEOF")

      # When tool_policy is disabled (--no-rewrite-tools), tool_use stays untouched while text_delta still rewrites
      disabled_rewriter = Ljack::Sse::StreamRewriter.new(
        transformer: transformer,
        tool_policy: Ljack::Tools::Policy.new(enabled: false)
      )
      disabled_raw = +""
      disabled_raw << sse("content_block_start", { "type" => "content_block_start", "index" => 0, "content_block" => { "type" => "tool_use", "id" => "d0", "name" => "mcp__esa__create_post", "input" => {} } })
      disabled_raw << sse("content_block_delta", { "type" => "content_block_delta", "index" => 0, "delta" => { "type" => "input_json_delta", "partial_json" => '{"body_md":"この機能を使用することができます。"}' } })
      disabled_raw << sse("content_block_stop", { "type" => "content_block_stop", "index" => 0 })

      disabled_out = disabled_rewriter.feed(disabled_raw) + disabled_rewriter.finish
      expect(collect_tool_input(disabled_out, 0)["body_md"]).to eq("この機能を使用することができます。")
    end
  end
end
