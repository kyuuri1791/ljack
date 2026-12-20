# frozen_string_literal: true

require_relative "test_helper"

class ServerManagerTest < Minitest::Test
  def test_default_model_spec_uses_qwen3_4b_and_default_lora
    spec = Ljack::Llm::ServerManager.resolve_model_spec
    assert_equal "Qwen3-4B-Instruct-2507-Q4_K_M.gguf", spec.filename
    assert spec.local_path.end_with?("/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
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
end
