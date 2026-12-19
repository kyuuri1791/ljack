# frozen_string_literal: true

require_relative "seq2seq"

module Ljack
  module Onnx
    # Dedicated background Thread worker for OnnxRuntime + Tokenizers.
    #
    # Uses `Thread::Queue` (Fiber-scheduler aware in Ruby 3.2+) for zero-FD non-blocking
    # handoff to `Async` Fibers, paired with `GvlReleasePatch` (`blocking: true` on
    # `OrtApi::Run`) so the `Async` event loop stays responsive during ONNX inference.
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

      def generate(text, max_new_tokens: 128, repetition_penalty: 1.0, min_copy_margin: 0.0)
        raise "InferenceWorker is closed" if @closed

        reply_queue = Thread::Queue.new
        @queue << [text, max_new_tokens, repetition_penalty, min_copy_margin, reply_queue]

        # Thread::Queue#pop cooperates natively with Async's Fiber scheduler (no IO.pipe FDs!)
        status, value = reply_queue.pop
        raise value if status == :error

        value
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

          text, max_new_tokens, repetition_penalty, min_copy_margin, reply_queue = item
          begin
            result = @seq2seq.generate(
              text,
              max_new_tokens: max_new_tokens,
              repetition_penalty: repetition_penalty,
              min_copy_margin: min_copy_margin
            )
            reply_queue << [:ok, result]
          rescue => e
            reply_queue << [:error, e]
          end
        end
      end
    end
  end
end
