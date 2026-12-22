# frozen_string_literal: true

require_relative "test_helper"

class ServerManagerTest < Minitest::Test
  def test_default_model_spec_uses_qwen3_4b_and_default_lora
    spec = Ljack::Llm::ServerManager.resolve_model_spec
    assert_equal "Qwen3-4B-Instruct-2507-Q6_K.gguf", spec.filename
    assert spec.local_path.end_with?("/models/Qwen3-4B-Instruct-2507-Q6_K.gguf")
    assert_equal Ljack::Llm::ServerManager::DEFAULT_LORA_ASSET, spec.default_lora_asset
    refute_nil spec.download_url
  end

  def test_custom_local_gguf_path
    Dir.mktmpdir do |dir|
      gguf = File.join(dir, "custom.gguf")
      File.write(gguf, "dummy")
      spec_local = Ljack::Llm::ServerManager.resolve_model_spec(gguf)
      assert_equal gguf, spec_local.local_path
      assert_nil spec_local.download_url
      assert_nil spec_local.default_lora_asset
    end
  end

  def test_build_command_uses_local_model_and_lora_flags
    config = Ljack::Config.new(speculative_decoding: true)
    mgr = Ljack::Llm::ServerManager.new(config)
    spec = Ljack::Llm::ServerManager.resolve_model_spec

    cmd_lora = mgr.build_command(
      bin: "/usr/local/bin/llama-server",
      port: 18080,
      model_spec: spec,
      lora_path: "/tmp/ljack-qwen3-4b-lora.gguf"
    )
    assert_equal(
      [
        "/usr/local/bin/llama-server",
        "--host", "127.0.0.1",
        "--port", "18080",
        "-ngl", "99",
        "-c", "1024",
        "-np", "1",
        "-fa", "on",
        "--spec-type", "ngram-simple",
        "--lora", "/tmp/ljack-qwen3-4b-lora.gguf",
        "-m", spec.local_path
      ],
      cmd_lora
    )

    config_no_spec = Ljack::Config.new(speculative_decoding: false)
    mgr_no_spec = Ljack::Llm::ServerManager.new(config_no_spec)
    cmd2 = mgr_no_spec.build_command(bin: "/usr/local/bin/llama-server", port: 18080, model_spec: spec, lora_path: nil)
    refute_includes cmd2, "--spec-type"
    refute_includes cmd2, "--lora"
  end

  def test_ensure_assets_auto_downloads_missing_defaults_on_first_run
    Dir.mktmpdir do |dir|
      fake_bin = File.join(dir, "llama-server")
      fake_model = File.join(dir, "model.gguf")
      fake_lora = File.join(dir, "lora.gguf")
      calls = []

      spec = Ljack::Llm::ServerManager::ModelSpec.new(
        filename: "Qwen3-4B-Instruct-2507-Q6_K.gguf",
        download_url: "https://example.com/model.gguf",
        local_path: fake_model,
        label: "Test Q6_K",
        default_lora_asset: "ljack-qwen3-4b-lora.gguf"
      )

      klass = Class.new(Ljack::Llm::ServerManager) do
        define_singleton_method(:find_binary) { |_explicit = nil| File.executable?(fake_bin) ? fake_bin : nil }
        define_singleton_method(:linux?) { false }
        define_singleton_method(:install_binary!) do |**_opts|
          calls << :install_binary
          File.write(fake_bin, "#!/bin/sh\n")
          File.chmod(0o755, fake_bin)
          fake_bin
        end
        define_singleton_method(:resolve_model_spec) { |_arg = nil| spec }
        define_singleton_method(:download_model!) do |s, **_opts|
          calls << :download_model
          File.write(s.local_path, "gguf")
          s.local_path
        end
        define_singleton_method(:default_lora_path) { |_asset| fake_lora }
        define_singleton_method(:download_lora!) do |dest_path:, **_opts|
          calls << :download_lora
          File.write(dest_path, "lora")
          dest_path
        end
      end

      mgr = klass.new(Ljack::Config.new, io: nil)
      bin_out, spec_out, lora_out = mgr.ensure_assets!

      assert_equal [:install_binary, :download_model, :download_lora], calls
      assert_equal fake_bin, bin_out
      assert_equal fake_model, spec_out.local_path
      assert_equal fake_lora, lora_out

      # Second run when cached must not trigger any network downloads
      calls.clear
      mgr2 = klass.new(Ljack::Config.new, io: nil)
      mgr2.ensure_assets!
      assert_empty calls
    end
  end

  def test_ensure_assets_raises_immediately_for_missing_explicit_custom_paths
    mgr_bad_model = Ljack::Llm::ServerManager.new(
      Ljack::Config.new(llama_server_bin: "/bin/sh", llm_model: "/nonexistent/custom.gguf"),
      io: nil
    )
    assert_raises(Ljack::Error) { mgr_bad_model.ensure_assets! }

    Dir.mktmpdir do |dir|
      custom_model = File.join(dir, "custom.gguf")
      File.write(custom_model, "dummy")
      mgr_bad_lora = Ljack::Llm::ServerManager.new(
        Ljack::Config.new(llama_server_bin: "/bin/sh", llm_model: custom_model, lora_path: "/nonexistent/custom-lora.gguf"),
        io: nil
      )
      assert_raises(Ljack::Error) { mgr_bad_lora.ensure_assets! }
    end
  end
end
