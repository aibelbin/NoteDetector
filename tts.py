import streamlit.components.v1 as components


def speak_in_browser(messages: list[str]):
    """
    Use the browser's built-in speechSynthesis API to speak messages.
    Injects a zero-height iframe with JavaScript — no server-side audio needed.
    """
    if not messages:
        return

    js_calls = "\n".join(
        "window.speechSynthesis.speak("
        f"new SpeechSynthesisUtterance(\"{m.replace(chr(34), chr(39))}\"));"
        for m in messages
    )
    components.html(f"<script>{js_calls}</script>", height=0, width=0)
