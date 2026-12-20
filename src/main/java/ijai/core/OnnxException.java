package ijai.core;

/** An error of ONNX Runtime, of a model or of its description. */
public class OnnxException extends RuntimeException {

	private static final long serialVersionUID = 1L;

	public OnnxException(String message) {
		super(message);
	}

	public OnnxException(String message, Throwable cause) {
		super(message, cause);
	}
}
