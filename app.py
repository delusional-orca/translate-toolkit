import gradio as gr

from translator import LANGUAGES, Translator

_cache = {}


def run(text, lang_name):
    code = next(k for k, v in LANGUAGES.items() if v == lang_name)
    if code not in _cache:
        _cache[code] = Translator(code)
    return _cache[code].translate(text)


demo = gr.Interface(
    fn=run,
    inputs=[gr.Textbox(lines=4, label="English text"), gr.Dropdown(list(LANGUAGES.values()), value="Hindi", label="Target language")],
    outputs=gr.Textbox(label="Translation"),
    title="English → ES / FR / IT / DE / HI",
    examples=[["How are you today?", "Hindi"], ["The weather is lovely this morning.", "French"]],
)

if __name__ == "__main__":
    demo.launch()
