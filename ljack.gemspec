# frozen_string_literal: true

require_relative "lib/ljack/version"

Gem::Specification.new do |spec|
  spec.name = "ljack"
  spec.version = Ljack::VERSION
  spec.authors = ["kyuuri1791"]
  spec.homepage = "https://github.com/kyuuri1791/ljack"
  spec.summary = "Local async SSE reverse proxy for naturalizing Japanese output via local LLM"
  spec.description = "Intercepts Anthropic Messages SSE/JSON responses via ANTHROPIC_BASE_URL and naturalizes Japanese prose across chat responses, MCP tools (e.g. esa, Slack, Notion, GitHub), Markdown file writes/edits, and gh/git descriptions in real time using a local llama-server (Metal / CUDA) with a fine-tuned LoRA adapter."
  spec.license = "MIT"
  spec.required_ruby_version = ">= 3.2.0"

  spec.metadata["bug_tracker_uri"] = "#{spec.homepage}/issues"
  spec.metadata["changelog_uri"] = "#{spec.homepage}/releases"

  spec.files = Dir.glob("{lib,exe}/**/*") + %w[README.md LICENSE.txt]
  spec.bindir = "exe"
  spec.executables = ["ljack"]
  spec.require_paths = ["lib"]

  spec.add_dependency "async", "~> 2.0"
  spec.add_dependency "async-http", "~> 0.80"
end
