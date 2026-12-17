// text_cli: the text side alone, for testing against the Python processor.
//   text_cli TOKENIZER_DIR encode < lines        one line of ids per input line (the line's text, newline excluded)
//   text_cli TOKENIZER_DIR prompt F0,F1,.. < script   the prompt's ids on one line, then its speech mask as 0/1
#include "vv_text.hpp"
#include <iostream>
int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: text_cli TOKENIZER_DIR encode|prompt [frames]\n"); return 2; }
    try {
        vvt::Tokenizer tk; tk.load(argv[1]); std::string mode = argv[2];
        if (mode == "encode") {
            std::string line;
            while (std::getline(std::cin, line)) {
                // the test sends each text JSON-escaped on one line, so that texts with newlines survive
                vvt::JsonParser p(line); std::string text = p.string(); bool first = true;
                try { for (int id : tk.encode(text)) { printf(first ? "%d" : " %d", id); first = false; } printf("\n"); }
                catch (const std::exception& e) { printf("ERROR %s\n", e.what()); }
            }
        } else {
            std::vector<int> frames; if (argc > 3) { std::stringstream ss(argv[3]); std::string x; while (std::getline(ss, x, ',')) if (!x.empty()) frames.push_back(std::stoi(x)); }
            std::stringstream ss; ss << std::cin.rdbuf(); vvt::Prompt p = vvt::build_prompt(tk, ss.str(), frames);
            for (size_t i = 0; i < p.ids.size(); ++i) printf(i ? " %d" : "%d", p.ids[i]); printf("\n");
            for (size_t i = 0; i < p.speech_mask.size(); ++i) printf("%d", (int)p.speech_mask[i]); printf("\n");
        }
    } catch (const std::exception& e) { fprintf(stderr, "%s\n", e.what()); return 1; }
    return 0;
}
