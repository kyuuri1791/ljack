# frozen_string_literal: true

require_relative "lib/ljack/version"

Gem::Specification.new do |spec|
  spec.name = "ljack"
  spec.version = Ljack::VERSION
  spec.authors = ["kyuuri1791"]
  spec.homepage = "https://github.com/kyuuri1791/ljack"
  spec.summary = "Local async + Ractor SSE reverse proxy with Pure Ruby ONNX Seq2Seq inference loop"
  spec.description = "Intercepts Anthropic SSE streams via ANTHROPIC_BASE_URL and rewrites Japanese text chunks using a Ractor worker pool and a Pure Ruby ONNX Seq2Seq inference loop."
  spec.license = "MIT"
  spec.required_ruby_version = ">= 4.0.0"

  spec.files = Dir.glob("{lib,exe,scripts}/**/*") + %w[README.md LICENSE.txt]
  spec.bindir = "exe"
  spec.executables = ["ljack"]
  spec.require_paths = ["lib"]

  spec.add_dependency "async", ">= 2.0"
  spec.add_dependency "async-http", ">= 0.80"
  spec.add_dependency "onnxruntime", ">= 0.9"
  spec.add_dependency "tokenizers", ">= 0.5"
end
