package ijai.core;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * A reader for the part of YAML that the descriptions of models use (bioimage.io: rdf.yaml,
 * bioimageio.yaml) and for JSON (which is also YAML): maps, lists, quoted, plain and multi-line
 * text, comments. Anchors, tags and several documents are not supported.
 * The result: Map, List, String, Double, Boolean or null.
 */
public final class Yaml {

	private static final class Line {

		final int indent;
		String text;
		final int number;

		Line(int indent, String text, int number) {
			this.indent = indent;
			this.text = text;
			this.number = number;
		}
	}

	/* The lines as they are (for block texts) and those with content */
	private final String[] raw;
	private final List<Line> lines = new ArrayList<>();
	private int at;

	public static Object parse(String text) {
		String t = text.strip();
		if(t.startsWith("{") || t.startsWith("[")) {
			Flow f = new Flow(t);
			Object o = f.value();
			f.end();
			return o;
		}
		Yaml y = new Yaml(text);
		if(y.lines.isEmpty())
			return null;
		Object o = y.block(y.lines.get(0).indent);
		if(y.at < y.lines.size())
			throw y.error("unexpected text");
		return o;
	}

	private Yaml(String text) {
		raw = text.replace("\r\n", "\n").replace('\t', ' ').split("\n", -1);
		for(int i = 0; i < raw.length; i++) {
			String s = raw[i].stripTrailing();
			String c = s.stripLeading();
			if(c.isEmpty() || c.startsWith("#") || c.equals("---") || c.equals("...") || c.startsWith("%"))
				continue;
			lines.add(new Line(s.length() - c.length(), c, i));
		}
	}

	private OnnxException error(String what) {
		Line l = lines.get(Math.min(at, lines.size() - 1));
		return new OnnxException("The description of the model can't be read: " + what + " in line " + (l.number + 1) + ": " + l.text);
	}

	/* The value whose lines start at the indent */
	private Object block(int indent) {
		Line l = lines.get(at);
		if(isItem(l.text))
			return list(l.indent);
		return keyEnd(l.text) >= 0 ? map(l.indent) : scalar(indent - 1, "");
	}

	private static boolean isItem(String s) {
		return s.equals("-") || s.startsWith("- ");
	}

	private List<Object> list(int indent) {
		List<Object> list = new ArrayList<>();
		while(at < lines.size() && lines.get(at).indent == indent && isItem(lines.get(at).text)) {
			Line l = lines.get(at);
			String rest = l.text.substring(1).stripLeading();
			if(rest.isEmpty() || rest.startsWith("#")) {
				at++;
				list.add(at < lines.size() && lines.get(at).indent > indent ? block(lines.get(at).indent) : null);
			} else if(isItem(rest) || keyEnd(rest) >= 0 && "{[\"'".indexOf(rest.charAt(0)) < 0 || keyEnd(rest) > 0 && "\"'".indexOf(rest.charAt(0)) >= 0) {
				/* A map or list that starts in the line of the "-" */
				int inner = indent + l.text.length() - rest.length();
				lines.set(at, new Line(inner, rest, l.number));
				list.add(block(inner));
			} else {
				at++;
				list.add(scalar(indent, rest));
			}
		}
		return list;
	}

	private Map<String, Object> map(int indent) {
		Map<String, Object> map = new LinkedHashMap<>();
		while(at < lines.size() && lines.get(at).indent == indent && !isItem(lines.get(at).text)) {
			String s = lines.get(at).text;
			int end = keyEnd(s);
			if(end < 0)
				throw error("\"key: value\" expected");
			String key = String.valueOf(plain(s.substring(0, end).strip(), true));
			String rest = s.substring(end + 1).strip();
			at++;
			if(rest.isEmpty() || rest.startsWith("#")) {
				Line n = at < lines.size() ? lines.get(at) : null;
				/* A list may have the indent of its key */
				boolean inner = n != null && (n.indent > indent || n.indent == indent && isItem(n.text));
				map.put(key, inner ? block(n.indent) : null);
			} else
				map.put(key, scalar(indent, rest));
		}
		if(at < lines.size() && lines.get(at).indent > indent)
			throw error("wrong indent");
		return map;
	}

	/* The position of the ":" after the key of a line, or -1 */
	private static int keyEnd(String s) {
		char q = s.charAt(0);
		int i = 0;
		if(q == '"' || q == '\'') {
			i = s.indexOf(q, 1) + 1;
			if(i <= 0)
				return -1;
			while(i < s.length() && s.charAt(i) == ' ')
				i++;
			return i < s.length() && s.charAt(i) == ':' ? i : -1;
		}
		if(q == '{' || q == '[')
			return -1;
		for(; i < s.length(); i++) {
			if(s.charAt(i) == ':' && (i + 1 == s.length() || s.charAt(i + 1) == ' '))
				return i;
			if(s.charAt(i) == '#' && i > 0 && s.charAt(i - 1) == ' ')
				return -1;
		}
		return -1;
	}

	/* A value that starts with the text and may go on in the next lines (indented more than the parent) */
	private Object scalar(int parent, String start) {
		if(start.startsWith("|") || start.startsWith(">"))
			return text(parent, start);
		StringBuilder s = new StringBuilder(start);
		char q = start.isEmpty() ? ' ' : start.charAt(0);
		if(q == '"' || q == '\'' || q == '{' || q == '[') {
			while(!complete(s, q) && at < lines.size())
				s.append(' ').append(lines.get(at++).text);
			Flow f = new Flow(s.toString());
			Object o = f.value();
			f.end();
			return o;
		}
		s = new StringBuilder(comment(start));
		while(at < lines.size() && lines.get(at).indent > parent)
			s.append(s.isEmpty() ? "" : " ").append(comment(lines.get(at++).text));
		return plain(s.toString(), false);
	}

	/* True if a quoted text or a list or map in brackets has its end */
	private static boolean complete(CharSequence s, char first) {
		int depth = 0;
		char quote = 0;
		for(int i = 0; i < s.length(); i++) {
			char c = s.charAt(i);
			if(quote != 0) {
				if(quote == '"' && c == '\\')
					i++;
				else if(c == quote) {
					quote = 0;
					if(depth == 0 && i > 0 && first == c && !(c == '\'' && i + 1 < s.length() && s.charAt(i + 1) == '\''))
						return true;
				}
			} else if(c == '"' || c == '\'' && (i == 0 || "[{,: ".indexOf(s.charAt(i - 1)) >= 0))
				quote = c;
			else if(c == '{' || c == '[')
				depth++;
			else if((c == '}' || c == ']') && --depth == 0)
				return true;
		}
		return false;
	}

	/* A block text: | keeps the lines, > joins them */
	private String text(int parent, String start) {
		boolean keep = start.startsWith("|");
		int row = lines.get(at - 1).number + 1, indent = -1;
		StringBuilder s = new StringBuilder();
		for(; row < raw.length; row++) {
			String l = raw[row].stripTrailing();
			int in = l.length() - l.stripLeading().length();
			if(l.isEmpty()) {
				s.append('\n');
				continue;
			}
			if(in <= parent)
				break;
			if(indent < 0)
				indent = in;
			s.append(l.substring(Math.min(in, indent))).append(keep ? '\n' : ' ');
		}
		while(at < lines.size() && lines.get(at).number < row)
			at++;
		return s.toString().strip();
	}

	private static String comment(String s) {
		int i = s.indexOf(" #");
		return i < 0 ? s : s.substring(0, i).stripTrailing();
	}

	/* The value of a text without quotes */
	private static Object plain(String s, boolean key) {
		if(s.length() > 1 && (s.startsWith("\"") && s.endsWith("\"") || s.startsWith("'") && s.endsWith("'")))
			return new Flow(s).value();
		if(key)
			return s;
		switch(s) {
			case "":
			case "~":
			case "null":
				return null;
			case "true":
			case "True":
				return Boolean.TRUE;
			case "false":
			case "False":
				return Boolean.FALSE;
			default:
		}
		if(s.matches("[-+]?(\\d+(\\.\\d*)?|\\.\\d+)([eE][-+]?\\d+)?"))
			return Double.valueOf(s);
		return s;
	}

	/* Lists and maps in brackets, quoted text: also JSON */
	private static final class Flow {

		final String s;
		int i;

		Flow(String s) {
			this.s = s;
		}

		OnnxException error(String what) {
			return new OnnxException("The description of the model can't be read: " + what + " at \""
					+ s.substring(Math.min(i, s.length()), Math.min(s.length(), i + 30)) + "\"");
		}

		void space() {
			while(i < s.length() && (Character.isWhitespace(s.charAt(i)) || s.charAt(i) == '#' && i > 0 && Character.isWhitespace(s.charAt(i - 1)))) {
				if(s.charAt(i) == '#')
					while(i < s.length() && s.charAt(i) != '\n')
						i++;
				else
					i++;
			}
		}

		void end() {
			space();
			if(i < s.length())
				throw error("unexpected text");
		}

		char peek() {
			space();
			if(i >= s.length())
				throw error("the end is missing");
			return s.charAt(i);
		}

		Object value() {
			char c = peek();
			if(c == '{') {
				i++;
				Map<String, Object> map = new LinkedHashMap<>();
				while(peek() != '}') {
					Object key = "\"'".indexOf(peek()) >= 0 ? quoted() : until(":,}");
					if(peek() != ':')
						throw error("\":\" expected");
					i++;
					map.put(String.valueOf(key), "},".indexOf(peek()) >= 0 ? null : value());
					if(peek() == ',')
						i++;
					else if(peek() != '}')
						throw error("\",\" or \"}\" expected");
				}
				i++;
				return map;
			}
			if(c == '[') {
				i++;
				List<Object> list = new ArrayList<>();
				while(peek() != ']') {
					list.add(value());
					if(peek() == ',')
						i++;
					else if(peek() != ']')
						throw error("\",\" or \"]\" expected");
				}
				i++;
				return list;
			}
			return c == '"' || c == '\'' ? quoted() : plain(until(",]}"), false);
		}

		String until(String end) {
			int a = i;
			while(i < s.length() && end.indexOf(s.charAt(i)) < 0)
				i++;
			return s.substring(a, i).strip();
		}

		String quoted() {
			char q = s.charAt(i++);
			StringBuilder b = new StringBuilder();
			while(true) {
				if(i >= s.length())
					throw error("the end of a text is missing");
				char c = s.charAt(i++);
				if(c == q) {
					if(q == '\'' && i < s.length() && s.charAt(i) == '\'') {
						b.append('\'');
						i++;
						continue;
					}
					return b.toString();
				}
				if(c != '\\' || q == '\'') {
					b.append(c);
					continue;
				}
				c = i < s.length() ? s.charAt(i++) : '\\';
				switch(c) {
					case 'n' -> b.append('\n');
					case 't' -> b.append('\t');
					case 'r' -> b.append('\r');
					case ' ' -> b.append(' ');
					case 'x', 'u' -> {
						int n = c == 'x' ? 2 : 4;
						if(i + n > s.length())
							throw error("a wrong \\" + c);
						b.append((char)Integer.parseInt(s.substring(i, i + n), 16));
						i += n;
					}
					default -> b.append(c);
				}
			}
		}
	}
}
