# frozen_string_literal: true

require "json"

module Ljack
  module Tools
    # Determines how `tool_use` blocks and their JSON string fields should be handled
    # so human-facing Japanese prose is naturalized while code, identifiers, paths,
    # search queries, enums, and `Edit.old_string` remain strictly untouched.
    class Policy
      MARKDOWN_FILE_EXT_RE = /\.(?:md|mdx|markdown|txt)\z/i

      PASSTHROUGH_TOOLS = %w[
        Read
        Glob
        Grep
        LS
        NotebookRead
        NotebookEdit
        TodoRead
        TodoWrite
        Task
        Agent
        WebSearch
        WebFetch
        KillShell
        BashOutput
        ToolSearch
        ListMcpResourcesTool
        ReadMcpResourceTool
        EnterPlanMode
      ].freeze

      WRITE_FILE_TOOLS = %w[Write CreateFile write_file].freeze
      EDIT_FILE_TOOLS = %w[Edit MultiEdit Replace edit_file str_replace_editor].freeze
      BASH_TOOLS = %w[Bash bash run_command].freeze

      READ_ONLY_ACTION_RE = /\A(?:get|list|search|find|fetch|read|delete|remove|count|check|ping|whoami|status)(?:_|\z)|_(?:search|list|lookup|query)\z/

      NON_PROSE_SCHEMA_FORMATS = %w[
        uri
        uri-reference
        iri
        url
        email
        idn-email
        hostname
        ipv4
        ipv6
        uuid
        date
        date-time
        time
        duration
        regex
        json-pointer
        relative-json-pointer
        byte
        binary
        password
      ].freeze

      PROSE_STRING_ARRAY_KEYS = %w[
        messages
        comments
        paragraphs
        texts
        lines
        notes
        summaries
        descriptions
      ].freeze

      SKIP_EXACT_KEYS = %w[
        id ids uid uuid slug handle key token secret password
        url uri href link endpoint host domain
        path file filename filepath file_path dir directory folder ext extension
        category categories tag tags label labels topic topics
        repo repository owner org organization team team_name workspace project space
        database db table collection bucket channel room thread_ts ts
        branch base head ref sha commit revision version
        user username login author updated_by created_by assignee assignees reviewer reviewers
        email mention mentions
        emoji icon color avatar locale lang language timezone tz
        type kind mode role status state stage priority severity visibility permission scope scopes
        action operation method event sort order direction cursor page_token
        filter q query jql cql gql graphql sql pattern regex glob selector xpath
        code script command cmd args env mime_type content_type media_type encoding charset format syntax
        old_string old_text old_str
      ].each_with_object({}) { |k, h| h[k] = true }.freeze

      SKIP_KEY_SUFFIX_RE = /(?:_id|_ids|_uid|_uuid|_key|_token|_secret|_url|_uri|_href|_path|_file|_dir|_type|_kind|_mode|_status|_state|_code|_sha|_ref|_at|_date|_time|_tz|_lang|_locale|_format|_encoding|_mime|_pattern|_regex|_query|_filter|_cursor|_name)\z/

      attr_reader :tool_schemas

      def self.from_request_body(body_bytes, enabled: true)
        return new(enabled: false) unless enabled
        return new(enabled: true) if body_bytes.nil? || body_bytes.empty?

        stripped = body_bytes.lstrip
        return new(enabled: true) unless stripped.start_with?("{")

        parsed = JSON.parse(stripped)
        schemas = {}
        if parsed.is_a?(Hash) && parsed["tools"].is_a?(Array)
          parsed["tools"].each do |tool|
            next unless tool.is_a?(Hash) && tool["name"].is_a?(String)

            schema = tool["input_schema"]
            schemas[tool["name"]] = schema if schema.is_a?(Hash)
          end
        end

        new(tool_schemas: schemas, enabled: true)
      rescue JSON::ParserError, EncodingError
        new(enabled: true)
      end

      def self.markdown_path?(path)
        return false unless path.is_a?(String) && !path.strip.empty?

        path.strip.match?(MARKDOWN_FILE_EXT_RE)
      end

      def initialize(tool_schemas: {}, enabled: true)
        @tool_schemas = tool_schemas || {}
        @enabled = enabled
      end

      def enabled?
        @enabled
      end

      # Returns one of:
      #   :passthrough   - leave tool_use input untouched
      #   :stream_json   - stream-rewrite eligible JSON string fields as partial_json arrives
      #   :buffered_write - stream when file_path arrives first, or buffer until file_path is known
      #   :buffered_edit - buffer .md Edit/MultiEdit (early-aborting to passthrough for code files)
      #   :buffered_bash - buffer targeted gh / git commit / .md heredoc commands
      def mode_for_tool(tool_name)
        return :passthrough unless @enabled
        return :passthrough if tool_name.nil? || tool_name.empty?
        return :passthrough if PASSTHROUGH_TOOLS.include?(tool_name)
        return :buffered_write if WRITE_FILE_TOOLS.include?(tool_name)
        return :buffered_edit if EDIT_FILE_TOOLS.include?(tool_name)
        return :buffered_bash if BASH_TOOLS.include?(tool_name)
        return :stream_json if tool_name == "AskUserQuestion" || tool_name == "ExitPlanMode"

        action = extract_action_name(tool_name)
        return :passthrough if action.match?(READ_ONLY_ACTION_RE)

        :stream_json
      end

      # Returns `:passthrough`, `:markdown`, or `:slash_prefixed_title` for a JSON string value
      # located at `key_path` (e.g. `["body_md"]`, `["post", "name"]`, `["questions", 0, "question"]`).
      def field_strategy(tool_name, key_path, observed_scalars = {})
        return :passthrough unless @enabled
        return :passthrough if key_path.nil? || key_path.empty?

        if WRITE_FILE_TOOLS.include?(tool_name)
          return write_file_field_strategy(key_path, observed_scalars)
        end

        if tool_name == "AskUserQuestion"
          leaf = nearest_string_key(key_path)
          return %w[question label description].include?(leaf) ? :markdown : :passthrough
        end

        if tool_name == "ExitPlanMode"
          return nearest_string_key(key_path) == "plan" ? :markdown : :passthrough
        end

        # Bare string arrays (e.g. tags: ["Rails", "Puma"]) are skipped unless explicitly prose lists
        if key_path.last.is_a?(Integer)
          parent_key = normalize_key(nearest_string_key(key_path))
          return PROSE_STRING_ARRAY_KEYS.include?(parent_key) ? :markdown : :passthrough
        end

        return :passthrough if blocked_by_schema?(tool_name, key_path)

        leaf_raw = key_path.last.to_s
        leaf = normalize_key(leaf_raw)
        return :slash_prefixed_title if leaf == "name" || leaf == "full_name"
        return :passthrough if SKIP_EXACT_KEYS[leaf] || leaf.match?(SKIP_KEY_SUFFIX_RE)

        # Also skip if an enclosing object container itself is a non-prose map (e.g. headers, env, metadata_ids)
        key_path[0...-1].each do |seg|
          next unless seg.is_a?(String)

          norm = normalize_key(seg)
          return :passthrough if %w[headers env environment query params variables].include?(norm)
        end

        :markdown
      end

      private

      def write_file_field_strategy(key_path, observed_scalars)
        return :passthrough unless key_path.length == 1 && %w[content file_text text].include?(key_path[0])

        target_path = observed_scalars["file_path"] || observed_scalars["path"]
        self.class.markdown_path?(target_path) ? :markdown : :passthrough
      end

      def blocked_by_schema?(tool_name, key_path)
        schema = @tool_schemas[tool_name]
        return false unless schema.is_a?(Hash)

        node = resolve_schema_node(schema, key_path)
        return false unless node.is_a?(Hash)

        return true if node.key?("enum") || node.key?("const") || node.key?("pattern")

        fmt = node["format"].to_s.downcase
        return true if !fmt.empty? && NON_PROSE_SCHEMA_FORMATS.include?(fmt)

        false
      end

      def resolve_schema_node(schema, key_path)
        node = schema
        key_path.each do |segment|
          return nil unless node.is_a?(Hash)

          if segment.is_a?(String)
            props = node["properties"]
            node = props.is_a?(Hash) ? props[segment] : nil
          elsif segment.is_a?(Integer)
            node = node["items"]
          else
            return nil
          end
        end
        node
      end

      def nearest_string_key(key_path)
        key_path.reverse_each do |seg|
          return seg if seg.is_a?(String)
        end
        ""
      end

      def extract_action_name(tool_name)
        base = tool_name.include?("__") ? tool_name.split("__").last : tool_name
        normalize_key(base)
      end

      def normalize_key(key)
        key.to_s
           .gsub(/([A-Z]+)([A-Z][a-z])/, '\1_\2')
           .gsub(/([a-z\d])([A-Z])/, '\1_\2')
           .tr("-", "_")
           .downcase
      end
    end
  end
end
