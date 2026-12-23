# frozen_string_literal: true

module Ljack
  module Tools
    # Selectively naturalizes human-facing Japanese Markdown/titles inside `Bash` tool calls
    # (specifically `gh pr/issue/release`, `git commit`, and `cat <<'EOF' > *.md` heredocs)
    # while leaving all other shell commands (`grep`, `rg`, `rspec`, scripts, etc.) untouched.
    module BashRewriter
      GH_SUBCOMMAND_RE = /(?:^|[;&|]\s*|\n\s*)(?:[A-Za-z_][A-Za-z0-9_]*=\S+\s+)*gh\s+(?:pr|issue|release)\s+(?:create|edit|comment)\b/
      GIT_COMMIT_RE = /(?:^|[;&|]\s*|\n\s*)(?:[A-Za-z_][A-Za-z0-9_]*=\S+\s+)*git\s+commit\b/
      MD_HEREDOC_REDIRECT_RE = /\bcat\s+<<-?\s*['"]?[A-Za-z_][A-Za-z0-9_]*['"]?[^\n]*>\s*[^\s;|&]+\.(?:md|mdx|markdown|txt)\b/i

      HEREDOC_OPEN_RE = /<<(-?)[ \t]*(['"]?)([A-Za-z_][A-Za-z0-9_]*)\2[^\n]*\n/
      UNESCAPED_SHELL_EXPANSION_RE = /(?<!\\)(?:\\\\)*[\$`]/

      SINGLE_QUOTED_BASH_RE = /'(?:[^']|'\\'')*'/
      DOUBLE_QUOTED_BASH_RE = /"(?:[^"\\]|\\.)*"/
      GH_PROSE_FLAG_RE = /(?<!\S)(--(?:title|body|notes)|-[tbn])([ \t]+|=)(#{SINGLE_QUOTED_BASH_RE}|#{DOUBLE_QUOTED_BASH_RE})(?!['"A-Za-z0-9_])/
      GIT_COMMIT_FLAG_RE = /(?<!\S)(--message|-m)([ \t]+|=)(#{SINGLE_QUOTED_BASH_RE}|#{DOUBLE_QUOTED_BASH_RE})(?!['"A-Za-z0-9_])/

      module_function

      def target_command?(command)
        return false unless command.is_a?(String) && !command.empty?

        command.match?(GH_SUBCOMMAND_RE) ||
          command.match?(GIT_COMMIT_RE) ||
          command.match?(MD_HEREDOC_REDIRECT_RE)
      end

      def rewrite_input(input_hash, &rewrite_markdown)
        return input_hash unless input_hash.is_a?(Hash)

        updated = input_hash.dup

        if updated["description"].is_a?(String) && !updated["description"].strip.empty?
          updated["description"] = rewrite_markdown.call(updated["description"])
        end

        if updated["command"].is_a?(String) && target_command?(updated["command"])
          updated["command"] = rewrite_command(updated["command"], &rewrite_markdown)
        end

        updated
      end

      def rewrite_command(command, &rewrite_markdown)
        return command unless target_command?(command)

        result = rewrite_heredocs(command, &rewrite_markdown)

        if result.match?(GH_SUBCOMMAND_RE)
          result = rewrite_quoted_flags(result, GH_PROSE_FLAG_RE, &rewrite_markdown)
        end

        if result.match?(GIT_COMMIT_RE)
          result = rewrite_quoted_flags(result, GIT_COMMIT_FLAG_RE, &rewrite_markdown)
        end

        result
      end

      def rewrite_heredocs(command, &rewrite_markdown)
        out = +""
        pos = 0

        while (m = command.match(HEREDOC_OPEN_RE, pos))
          open_start = m.begin(0)
          body_start = m.end(0)
          allow_tabs = (m[1] == "-")
          quote_char = m[2]
          delimiter = m[3]

          close_re = if allow_tabs
                       /\A(.*?\n)(\t*#{Regexp.escape(delimiter)})(?=\r?\n|\z)/m
                     else
                       /\A(.*?\n)(#{Regexp.escape(delimiter)})(?=\r?\n|\z)/m
                     end

          rest = command[body_start..]
          close_match = rest&.match(close_re)

          # Also handle empty-body heredocs (`<<'EOF'\nEOF`)
          if close_match.nil?
            empty_re = allow_tabs ? /\A()(\t*#{Regexp.escape(delimiter)})(?=\r?\n|\z)/ : /\A()(#{Regexp.escape(delimiter)})(?=\r?\n|\z)/
            close_match = rest&.match(empty_re)
          end

          unless close_match
            out << command[pos...body_start]
            pos = body_start
            next
          end

          body = close_match[1]
          closing_line = close_match[2]
          after_close = body_start + close_match.end(0)

          out << command[pos...body_start]

          # In POSIX sh/bash, unquoted <<EOF expands $VAR / $(...) / `...`; skip if unquoted & has expansions
          if body.empty? || (quote_char.empty? && body.match?(UNESCAPED_SHELL_EXPANSION_RE))
            out << body << closing_line
          else
            rewritten = rewrite_markdown.call(body)
            rewritten = "#{rewritten}\n" if body.end_with?("\n") && !rewritten.end_with?("\n")

            if heredoc_delimiter_collision?(rewritten, delimiter, allow_tabs: allow_tabs)
              out << body << closing_line
            else
              out << rewritten << closing_line
            end
          end

          pos = after_close
        end

        out << command[pos..]
        out
      end

      def heredoc_delimiter_collision?(body, delimiter, allow_tabs:)
        body.each_line do |line|
          stripped = line.chomp("\n").chomp("\r")
          stripped = stripped.sub(/\A\t+/, "") if allow_tabs
          return true if stripped == delimiter
        end
        false
      end

      def rewrite_quoted_flags(command, flag_re, &rewrite_markdown)
        command.gsub(flag_re) do |full_match|
          flag = Regexp.last_match(1)
          sep = Regexp.last_match(2)
          quoted_literal = Regexp.last_match(3)

          if quoted_literal.start_with?("'")
            single_inner = quoted_literal[1...-1].gsub("'\\''", "'")
            rewritten = rewrite_markdown.call(single_inner)
            escaped = rewritten.gsub("'", "'\\\\''")
            "#{flag}#{sep}'#{escaped}'"
          else
            double_inner = quoted_literal[1...-1]
            if double_inner.match?(UNESCAPED_SHELL_EXPANSION_RE)
              # Contains $(cat <<'EOF'...) or $VAR; leave outer double quotes untouched
              full_match
            else
              unescaped = unescape_bash_double_quotes(double_inner)
              rewritten = rewrite_markdown.call(unescaped)
              escaped = escape_bash_double_quotes(rewritten)
              "#{flag}#{sep}\"#{escaped}\""
            end
          end
        end
      end

      def unescape_bash_double_quotes(str)
        str.gsub(/\\(["\\$`])/, '\1')
      end

      def escape_bash_double_quotes(str)
        str.gsub(/([\\"$`])/, '\\\\\1')
      end
    end
  end
end
