# frozen_string_literal: true

require_relative "test_helper"
require "async"

class OnnxSeq2SeqTest < Minitest::Test
  def test_logit_selector_repetition_penalty
    logits = [0.1, 5.0, 4.0, 0.2]
    assert_equal 1, Ljack::Onnx::LogitSelector.select_greedy(logits, [], repetition_penalty: 1.0)
    assert_equal 2, Ljack::Onnx::LogitSelector.select_greedy(logits, [1], repetition_penalty: 2.0)
  end

  def test_demo_model_runs_pure_ruby_seq2seq_loop
    Dir.mktmpdir do |dir|
      Ljack::Onnx::DemoModelBuilder.build(dir)
      model = Ljack::Onnx::Seq2Seq.new(dir)

      info = model.inspect_model
      assert_equal :stateless, info[:mode]
      assert_equal :simple_vocab, info[:tokenizer_backend]
      assert_equal %w[input_ids attention_mask], info[:encoder][:inputs].map { |i| i[:name] }
      assert_equal %w[logits], info[:decoder][:outputs].map { |o| o[:name] }

      out = model.generate("重要な点として、この機能を使用することができます。", max_new_tokens: 64)
      assert_equal "この機能を使えます。", out

      out2 = model.generate("設定を行う必要があります。", max_new_tokens: 64)
      assert_equal "設定が必要です。", out2

      # Out-of-vocabulary kanji (e.g. CSSの見た目・色・背景・動き) should not be dropped
      out3 = model.generate("CSSは見た目の色や背景を指定することができます。", max_new_tokens: 64)
      assert_equal "CSSは見た目の色や背景を指定できます。", out3
    end
  end

  def test_inference_worker_runs_non_blockingly_inside_async
    Dir.mktmpdir do |dir|
      Ljack::Onnx::DemoModelBuilder.build(dir)
      worker = Ljack::Onnx::InferenceWorker.new(dir)
      begin
        outputs = nil
        Async do |task|
          tasks = [
            task.async { worker.generate("この機能を使用することができます。", max_new_tokens: 64) },
            task.async { worker.generate("結果を確認することができます。", max_new_tokens: 64) }
          ]
          outputs = tasks.map(&:wait)
        end

        assert_equal ["この機能を使えます。", "結果を確認できます。"], outputs
      ensure
        worker.shutdown
      end
    end
  end
end
