package ijai.core;

/** An object found by a detection model (YOLO): a box and, with a segmentation model, its pixels. */
public final class Detection {

	/** The box in pixels of the image: from x0, y0 to x1, y1 (the upper left corner of the image is 0, 0). */
	public final double x0, y0, x1, y1;
	public final float score;
	public final int classNumber;
	/** The pixels within getX() ... getX() + getWidth() - 1 etc. that belong to the object, or null: the whole box. */
	public final byte[] mask;
	private final int x, y, width, height;
	/* The tile it was found in */
	final int tile;

	Detection(double x0, double y0, double x1, double y1, float score, int classNumber, int tile, int[] bounds, byte[] mask) {
		this.x0 = x0;
		this.y0 = y0;
		this.x1 = x1;
		this.y1 = y1;
		this.score = score;
		this.classNumber = classNumber;
		this.tile = tile;
		this.mask = mask;
		x = bounds[0];
		y = bounds[1];
		width = bounds[2];
		height = bounds[3];
	}

	/** The pixels whose centres are within the box and the image: x, y, width, height (may be 0). */
	static int[] bounds(double x0, double y0, double x1, double y1, int w, int h) {
		int a = (int)Math.max(0, Math.ceil(x0 - 0.5)), b = (int)Math.max(0, Math.ceil(y0 - 0.5));
		int c = (int)Math.min(w, Math.ceil(x1 - 0.5)), d = (int)Math.min(h, Math.ceil(y1 - 0.5));
		return new int[]{a, b, Math.max(0, c - a), Math.max(0, d - b)};
	}

	public int getX() {
		return x;
	}

	public int getY() {
		return y;
	}

	public int getWidth() {
		return width;
	}

	public int getHeight() {
		return height;
	}

	/** True if the pixel belongs to the object. */
	public boolean contains(int px, int py) {
		return px >= x && py >= y && px < x + width && py < y + height && (mask == null || mask[(py - y) * width + px - x] != 0);
	}

	/** The number of pixels. */
	public int getSize() {
		if(mask == null)
			return width * height;
		int n = 0;
		for(byte b : mask)
			n += b != 0 ? 1 : 0;
		return n;
	}

	double area() {
		return (x1 - x0) * (y1 - y0);
	}

	/* The common area of the boxes */
	double common(Detection d) {
		double w = Math.min(x1, d.x1) - Math.max(x0, d.x0), h = Math.min(y1, d.y1) - Math.max(y0, d.y0);
		return w <= 0 || h <= 0 ? 0 : w * h;
	}
}
