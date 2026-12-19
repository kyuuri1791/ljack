# frozen_string_literal: true

module Ljack
  module Onnx
    # Pure Ruby, Ractor-safe next-token selector (Greedy decoding + repetition penalty).
    module LogitSelector
      module_function

      def select_greedy(logits, generated_ids = nil, repetition_penalty: 1.0)
        return 0 if logits.nil? || logits.empty?

        penalized = nil
        if repetition_penalty && repetition_penalty != 1.0 && generated_ids && !generated_ids.empty?
          penalized = {}
          generated_ids.each { |id| penalized[id] = true }
        end

        best_id = 0
        best_score = -Float::INFINITY

        i = 0
        len = logits.length
        while i < len
          score = logits[i]
          if penalized && penalized[i]
            score = score < 0.0 ? score * repetition_penalty : score / repetition_penalty
          end
          if score > best_score
            best_score = score
            best_id = i
          end
          i += 1
        end

        best_id
      end
    end
  end
end
