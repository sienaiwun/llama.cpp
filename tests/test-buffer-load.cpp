#include "llama.h"
#include "get-model.h"

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <fstream>

int main(int argc, char *argv[] ) {
    auto * model_path = get_model_or_exit(argc, argv);
    
    // Read file into buffer
    std::ifstream file(model_path, std::ios::binary | std::ios::ate);
    if (!file) {
        fprintf(stderr, "failed to open '%s'\n", model_path);
        return EXIT_FAILURE;
    }
    
    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    
    std::vector<char> buffer(size);
    if (!file.read(buffer.data(), size)) {
        fprintf(stderr, "failed to read '%s'\n", model_path);
        return EXIT_FAILURE;
    }
    
    fprintf(stderr, "loaded '%s' into buffer (%zu bytes)\n", model_path, (size_t)size);

    llama_backend_init();
    auto params = llama_model_default_params();
    params.vocab_only = true;
    
    // Test loading from file first
    fprintf(stderr, "testing load from file...\n");
    struct llama_model * model_file = llama_model_load_from_file(model_path, params);
    if (model_file == nullptr) {
        fprintf(stderr, "failed to load model from file\n");
    } else {
        fprintf(stderr, "successfully loaded model from file\n");
        llama_model_free(model_file);
    }

    // Test loading from buffer
    fprintf(stderr, "testing load from buffer...\n");
    params.use_mmap = false; // mmap not supported for buffer
    
    struct llama_model * model = llama_model_load_from_buffer(buffer.data(), buffer.size(), params);
    
    if (model == nullptr) {
        fprintf(stderr, "failed to load model from buffer\n");
        llama_backend_free();
        return EXIT_FAILURE;
    }
    
    fprintf(stderr, "successfully loaded model from buffer\n");
    
    llama_model_free(model);
    llama_backend_free();
    
    return EXIT_SUCCESS;
}
