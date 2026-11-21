# The model and frontend tables are read from ../../vu_tiny_model, where
# scripts/vu2024_esp/export_tflite.py writes them, so a re-export needs no copying.
set(model_dir "${CMAKE_CURRENT_LIST_DIR}/../../vu_tiny_model")

set(embed_files "")
if(CONFIG_VU_RUN_SELFTEST)
    set(embed_files "golden.bin")  # scripts/vu2024_esp/make_golden.py
endif()

idf_component_register(
    SRCS "main.cc" "vu_frontend.c" "${model_dir}/vu_tiny_model_data.cc" "${model_dir}/vu_tiny_frontend.c"
    INCLUDE_DIRS "." "${model_dir}"
    PRIV_REQUIRES esp_driver_i2s esp_driver_gpio esp_driver_uart esp_timer
    EMBED_FILES ${embed_files})
