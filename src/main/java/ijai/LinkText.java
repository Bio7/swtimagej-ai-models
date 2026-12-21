package ijai;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import org.eclipse.swt.SWT;
import org.eclipse.swt.custom.StyleRange;
import org.eclipse.swt.custom.StyledText;
import org.eclipse.swt.graphics.Font;
import org.eclipse.swt.graphics.FontData;
import org.eclipse.swt.graphics.Point;
import org.eclipse.swt.program.Program;
import org.eclipse.swt.widgets.Composite;
import org.eclipse.swt.widgets.Event;

/*
 * A read-only text whose web addresses and DOIs are links: underlined, the hand cursor over them, a click opens the
 * browser (a DOI at doi.org). The text can still be selected and copied; a click that selects text opens nothing.
 * A first line "# Title" is a headline (large, bold); "[text](https://...)" shows the text as a link to the address.
 */
final class LinkText {

	/* https or http addresses, and DOIs ("10.7554/eLife.72601"); a dot, comma or bracket at the end is not part of it */
	private static final Pattern NAMED = Pattern.compile("\\[([^\\]\\n]+)]\\((https?://[^\\s)]+)\\)");
	private static final Pattern LINK = Pattern.compile("https?://[^\\s\"'<>]+[^\\s\"'<>.,;:)\\]]|(?<![\\w/.])10\\.\\d{4,9}/[^\\s\"'<>]+[^\\s\"'<>.,;:)\\]]");

	record Link(int start, int end, String url) {
	}

	private final StyledText text;
	private final List<Link> links = new ArrayList<>();
	private final Font headline;

	LinkText(Composite parent) {
		text = new StyledText(parent, SWT.BORDER | SWT.MULTI | SWT.READ_ONLY | SWT.WRAP | SWT.V_SCROLL);
		text.setMargins(4, 3, 4, 3);
		text.setBackground(parent.getDisplay().getSystemColor(SWT.COLOR_WIDGET_BACKGROUND));
		FontData[] fd = text.getFont().getFontData();
		for(FontData f : fd) {
			f.setStyle(SWT.BOLD);
			f.setHeight(Math.round(f.getHeight() * 1.35f));
		}
		headline = new Font(parent.getDisplay(), fd);
		text.addDisposeListener(e -> headline.dispose());
		text.addListener(SWT.MouseMove, e -> {
			Link l = at(e);
			text.setCursor(l == null ? null : text.getDisplay().getSystemCursor(SWT.CURSOR_HAND));
			text.setToolTipText(l == null ? null : l.url);
		});
		text.addListener(SWT.MouseUp, e -> {
			Link l = e.button == 1 ? at(e) : null;
			Point sel = text.getSelection();
			if(l != null && sel.x == sel.y)
				Program.launch(l.url);
		});
	}

	StyledText control() {
		return text;
	}

	List<Link> links() {
		return links;
	}

	void show(String s) {
		links.clear();
		List<StyleRange> styles = new ArrayList<>();
		// the headline
		String title = null;
		if(s.startsWith("# ")) {
			int end = s.indexOf('\n');
			title = end < 0 ? s.substring(2) : s.substring(2, end);
			s = title + (end < 0 ? "" : s.substring(end));
		}
		// named links: [text](address)
		StringBuilder plain = new StringBuilder();
		Matcher n = NAMED.matcher(s);
		int from = 0;
		List<Link> named = new ArrayList<>();
		while(n.find()) {
			plain.append(s, from, n.start());
			named.add(new Link(plain.length(), plain.length() + n.group(1).length(), n.group(2)));
			plain.append(n.group(1));
			from = n.end();
		}
		plain.append(s.substring(from));
		String shown = plain.toString();
		text.setText(shown);
		if(title != null) {
			StyleRange r = new StyleRange();
			r.start = 0;
			r.length = title.length();
			r.font = headline;
			styles.add(r);
		}
		links.addAll(named);
		Matcher m = LINK.matcher(shown);
		while(m.find()) {
			int start = m.start(), end = m.end();
			if(named.stream().anyMatch(l -> start < l.end && end > l.start))
				continue;
			String found = m.group();
			links.add(new Link(start, end, found.startsWith("10.") ? "https://doi.org/" + found : found));
		}
		links.sort((x, y) -> Integer.compare(x.start, y.start));
		for(Link l : links) {
			StyleRange r = new StyleRange(l.start, l.end - l.start, text.getDisplay().getSystemColor(SWT.COLOR_LINK_FOREGROUND), null);
			r.underline = true;
			r.underlineStyle = SWT.UNDERLINE_LINK;
			styles.add(r);
		}
		styles.sort((x, y) -> Integer.compare(x.start, y.start));
		text.setStyleRanges(styles.toArray(new StyleRange[0]));
	}

	private Link at(Event e) {
		int offset = text.getOffsetAtPoint(new Point(e.x, e.y));
		if(offset < 0)
			return null;
		for(Link l : links)
			if(offset >= l.start && offset < l.end)
				return l;
		return null;
	}
}
