# frozen_string_literal: true

require_relative "seq2seq"

module Ljack
  module Onnx
    # Dedicated Main-Ractor background Thread worker for OnnxRuntime + Tokenizers.
    #
    # Because `onnxruntime` (FFI) and `tokenizers` (Rust/Magnus) are main-Ractor-only
    # in Ruby 4.0, running them on a dedicated Thread bridged via `IO.pipe` keeps
    # `Async`'s event loop completely responsive during autoregressive ONNX decoding.
    class InferenceWorker
      attr_reader :seq2seq

      def initialize(model_dir, intra_op_num_threads: nil, logit_selector: nil)
        @seq2seq = Seq2Seq.new(
          model_dir,
          intra_op_num_threads: intra_op_num_threads,
          logit_selector: logit_selector
        )
        @queue = Thread::Queue.new
        @closed = false
        @thread = Thread.new { run_loop }
        @thread.abort_on_exception = false
      end

      def inspect_model
        @seq2seq.inspect_model
      end

      def generate(text, max_new_tokens: 128, repetition_penalty: 1.0)
        raise "InferenceWorker is closed" if @closed

        reader, writer = IO.pipe
        box = { result: nil, error: nil }
        @queue << [text, max_new_tokens, repetition_penalty, box, writer]

        # Yields cleanly to Async Fiber scheduler when running inside Async
        reader.read(1)
        reader.close

        raise box[:error] if box[:error]

        box[:result]
      end

      def shutdown
        return if @closed

        @closed = true
        @queue << :shutdown
        @thread.join(2)
      end

      private

      def run_loop
        loop do
          item = @queue.pop
          break if item == :shutdown

          text, max_new_tokens, repetition_penalty, box, writer = item
          begin
            box[:result] = @seq2seq.generate(
              text,
              max_new_tokens: max_new_tokens,
              repetition_penalty: repetition_penalty
            )
          rescue => e
            box[:error] = e
          ensure
            begin
              writer.write("1")
              writer.close
            rescue IOError
              nil
            end
          end
        end
      end
    end
  end
end
