// Tell GLFW to include the modern Core Profile header on macOS
#ifdef __APPLE__
#define GL_SILENCE_DEPRECATION
#define GLFW_INCLUDE_GLCOREARB
#endif

#include <iostream>
#include <string>
#include <cstddef>
#include <GLFW/glfw3.h>

// --- Fallback definitions for GL constants ---
#ifndef GL_VERTEX_SHADER
#define GL_VERTEX_SHADER 0x8B31
#endif
#ifndef GL_FRAGMENT_SHADER
#define GL_FRAGMENT_SHADER 0x8B30
#endif
#ifndef GL_COMPILE_STATUS
#define GL_COMPILE_STATUS 0x8B81
#endif
#ifndef GL_LINK_STATUS
#define GL_LINK_STATUS 0x8B82
#endif
#ifndef GL_INFO_LOG_LENGTH
#define GL_INFO_LOG_LENGTH 0x8B84
#endif
#ifndef GL_ARRAY_BUFFER
#define GL_ARRAY_BUFFER 0x8892
#endif
#ifndef GL_ELEMENT_ARRAY_BUFFER
#define GL_ELEMENT_ARRAY_BUFFER 0x8893
#endif
#ifndef GL_STATIC_DRAW
#define GL_STATIC_DRAW 0x88E4
#endif

// --- OpenGL Loader ---
#ifndef __APPLE__
// On Windows/Linux, we manually load the function pointers
#define DECL_GL_FUNC(ret, name, ...) \
    typedef ret (*PFN_##name)(__VA_ARGS__); \
    PFN_##name name = nullptr;

DECL_GL_FUNC(GLuint, glCreateShader, GLenum)
DECL_GL_FUNC(void, glShaderSource, GLuint, GLsizei, const GLchar* const*, const GLint*)
DECL_GL_FUNC(void, glCompileShader, GLuint)
DECL_GL_FUNC(void, glGetShaderiv, GLuint, GLenum, GLint*)
DECL_GL_FUNC(void, glGetShaderInfoLog, GLuint, GLsizei, GLsizei*, GLchar*)
DECL_GL_FUNC(GLuint, glCreateProgram, void)
DECL_GL_FUNC(void, glAttachShader, GLuint, GLuint)
DECL_GL_FUNC(void, glLinkProgram, GLuint)
DECL_GL_FUNC(void, glGetProgramiv, GLuint, GLenum, GLint*)
DECL_GL_FUNC(void, glGetProgramInfoLog, GLuint, GLsizei, GLsizei*, GLchar*)
DECL_GL_FUNC(void, glUseProgram, GLuint)
DECL_GL_FUNC(void, glDeleteShader, GLuint)
DECL_GL_FUNC(void, glGenVertexArrays, GLsizei, GLuint*)
DECL_GL_FUNC(void, glBindVertexArray, GLuint)
DECL_GL_FUNC(void, glDeleteVertexArrays, GLsizei, const GLuint*)
DECL_GL_FUNC(void, glGenBuffers, GLsizei, GLuint*)
DECL_GL_FUNC(void, glBindBuffer, GLenum, GLuint)
DECL_GL_FUNC(void, glBufferData, GLenum, GLsizeiptr, const void*, GLenum)
DECL_GL_FUNC(void, glDeleteBuffers, GLsizei, const GLuint*)
DECL_GL_FUNC(void, glVertexAttribPointer, GLuint, GLint, GLenum, GLboolean, GLsizei, const void*)
DECL_GL_FUNC(void, glEnableVertexAttribArray, GLuint)
DECL_GL_FUNC(GLint, glGetUniformLocation, GLuint, const GLchar*)
DECL_GL_FUNC(void, glUniform1i, GLint, GLint)
DECL_GL_FUNC(void, glUniform1f, GLint, GLfloat)
DECL_GL_FUNC(void, glUniform2f, GLint, GLfloat, GLfloat)
DECL_GL_FUNC(void, glDrawElements, GLenum, GLsizei, GLenum, const void*)

#define LOAD_GL_FUNC(name) name = (PFN_##name)glfwGetProcAddress(#name)

void loadGLFunctions() {
    LOAD_GL_FUNC(glCreateShader); LOAD_GL_FUNC(glShaderSource);
    LOAD_GL_FUNC(glCompileShader); LOAD_GL_FUNC(glGetShaderiv);
    LOAD_GL_FUNC(glGetShaderInfoLog); LOAD_GL_FUNC(glCreateProgram);
    LOAD_GL_FUNC(glAttachShader); LOAD_GL_FUNC(glLinkProgram);
    LOAD_GL_FUNC(glGetProgramiv); LOAD_GL_FUNC(glGetProgramInfoLog);
    LOAD_GL_FUNC(glUseProgram); LOAD_GL_FUNC(glDeleteShader);
    LOAD_GL_FUNC(glGenVertexArrays); LOAD_GL_FUNC(glBindVertexArray);
    LOAD_GL_FUNC(glDeleteVertexArrays); LOAD_GL_FUNC(glGenBuffers);
    LOAD_GL_FUNC(glBindBuffer); LOAD_GL_FUNC(glBufferData);
    LOAD_GL_FUNC(glDeleteBuffers); LOAD_GL_FUNC(glVertexAttribPointer);
    LOAD_GL_FUNC(glEnableVertexAttribArray); LOAD_GL_FUNC(glGetUniformLocation);
    LOAD_GL_FUNC(glUniform1i); LOAD_GL_FUNC(glUniform1f);
    LOAD_GL_FUNC(glUniform2f); LOAD_GL_FUNC(glDrawElements);
}
#else
// On macOS, the GLFW_INCLUDE_GLCOREARB macro handles loading the modern functions natively.
void loadGLFunctions() {
    // Do nothing
}
#endif

// --- Shader Sources ---
const char* vertexShaderSource = R"(
#version 410 core
layout (location = 0) in vec2 aPos;
void main() {
    gl_Position = vec4(aPos, 0.0, 1.0);
}
)";

const char* fragmentShaderSource = R"(
#version 410 core
out vec4 FragColor;

uniform vec2 u_resolution;
uniform float u_time;
uniform float u_speed;
uniform int u_theme;

float hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

void main() {
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_resolution.xy) / u_resolution.y;
    float r = max(length(uv), 0.001); 
    float a = atan(uv.y, uv.x);

    vec2 tuv = vec2(0.15 / r, a / 3.14159265);
    tuv.x += u_time * u_speed;

    vec3 col = vec3(0.0);

    if (u_theme == 0) { // SPACE
        col = vec3(0.02, 0.0, 0.05);
        vec2 star_uv = floor(tuv * 40.0);
        float star_val = hash(star_uv);
        if (star_val > 0.97) {
            float twinkle = sin(u_time * 2.0 + star_val * 10.0) * 0.5 + 0.5;
            col += vec3(0.8, 0.9, 1.0) * (star_val - 0.97) * 30.0 * twinkle;
        }
        col += vec3(0.3, 0.1, 0.6) * exp(-r * 4.0) * 0.5;
    } 
    else if (u_theme == 1) { // CORRIDOR
        col = vec3(0.05, 0.05, 0.08);
        vec2 grid = abs(fract(tuv * vec2(15.0, 8.0)) - 0.5);
        float line = min(grid.x, grid.y);
        col += vec3(0.0, 0.8, 1.0) * smoothstep(0.05, 0.0, line) * 0.6;
        float strips = smoothstep(0.4, 0.5, abs(fract(tuv.y * 2.0) - 0.5));
        col += vec3(1.0, 0.5, 0.0) * strips * 0.3;
        col *= exp(-r * 3.0);
    } 
    else if (u_theme == 2) { // NEON
        col = vec3(0.0);
        float rings = sin(tuv.x * 20.0 - u_time * 3.0);
        col += vec3(1.0, 0.0, 0.6) * smoothstep(0.7, 1.0, rings) * exp(-r * 2.5);
        float rays = sin(tuv.y * 12.0 + u_time);
        col += vec3(0.0, 1.0, 1.0) * smoothstep(0.8, 1.0, rays) * exp(-r * 4.0);
        col += vec3(1.0, 0.2, 0.8) * exp(-r * 15.0);
    }

    col += vec3(0.9, 0.95, 1.0) * exp(-r * 12.0) * 0.4;
    col = pow(col, vec3(0.9));

    FragColor = vec4(col, 1.0);
}
)";

// --- Helper Functions ---
void checkCompileErrors(unsigned int shader, std::string type) {
    int success;
    char infoLog[1024];
    if (type != "PROGRAM") {
        glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
        if (!success) {
            glGetShaderInfoLog(shader, 1024, NULL, infoLog);
            std::cerr << "ERROR::SHADER_COMPILATION_ERROR: " << infoLog << "\n";
        }
    } else {
        glGetProgramiv(shader, GL_LINK_STATUS, &success);
        if (!success) {
            glGetProgramInfoLog(shader, 1024, NULL, infoLog);
            std::cerr << "ERROR::PROGRAM_LINKING_ERROR: " << infoLog << "\n";
        }
    }
}

// --- Input Handling ---
float speed = 0.5f;
int theme = 0;

void processInput(GLFWwindow* window) {
    if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS)
        glfwSetWindowShouldClose(window, true);

    if (glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS) {
        speed += 0.01f;
        if (speed > 5.0f) speed = 5.0f;
    }
    if (glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS) {
        speed -= 0.01f;
        if (speed < 0.0f) speed = 0.0f;
    }

    if (glfwGetKey(window, GLFW_KEY_1) == GLFW_PRESS) theme = 0;
    if (glfwGetKey(window, GLFW_KEY_2) == GLFW_PRESS) theme = 1;
    if (glfwGetKey(window, GLFW_KEY_3) == GLFW_PRESS) theme = 2;
}

int main() {
    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW\n";
        return -1;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
#ifdef __APPLE__
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
#endif

    GLFWwindow* window = glfwCreateWindow(1280, 720, "OpenGL 4.1 Tunnel Simulator", NULL, NULL);
    if (!window) {
        std::cerr << "Failed to create GLFW window\n";
        glfwTerminate();
        return -1;
    }
    glfwMakeContextCurrent(window);

    // Load OpenGL functions (No-op on macOS, loads pointers on Win/Lin)
    loadGLFunctions();

    // Build shaders
    unsigned int vertexShader = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(vertexShader, 1, &vertexShaderSource, NULL);
    glCompileShader(vertexShader);
    checkCompileErrors(vertexShader, "VERTEX");

    unsigned int fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(fragmentShader, 1, &fragmentShaderSource, NULL);
    glCompileShader(fragmentShader);
    checkCompileErrors(fragmentShader, "FRAGMENT");

    unsigned int shaderProgram = glCreateProgram();
    glAttachShader(shaderProgram, vertexShader);
    glAttachShader(shaderProgram, fragmentShader);
    glLinkProgram(shaderProgram);
    checkCompileErrors(shaderProgram, "PROGRAM");

    glDeleteShader(vertexShader);
    glDeleteShader(fragmentShader);

    // Setup full-screen quad
    float vertices[] = { -1.0f, 1.0f,  -1.0f, -1.0f,  1.0f, -1.0f,  1.0f, 1.0f };
    unsigned int indices[] = { 0, 1, 2,  0, 2, 3 };

    unsigned int VAO, VBO, EBO;
    glGenVertexArrays(1, &VAO);
    glGenBuffers(1, &VBO);
    glGenBuffers(1, &EBO);

    glBindVertexArray(VAO);
    glBindBuffer(GL_ARRAY_BUFFER, VBO);
    glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, EBO);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(indices), indices, GL_STATIC_DRAW);

    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);

    int locResolution = glGetUniformLocation(shaderProgram, "u_resolution");
    int locTime = glGetUniformLocation(shaderProgram, "u_time");
    int locSpeed = glGetUniformLocation(shaderProgram, "u_speed");
    int locTheme = glGetUniformLocation(shaderProgram, "u_theme");

    std::cout << "Controls:\n  UP/DOWN: Speed\n  1: Space | 2: Corridor | 3: Neon\n  ESC: Exit\n";

    while (!glfwWindowShouldClose(window)) {
        processInput(window);

        int width, height;
        glfwGetFramebufferSize(window, &width, &height);
        glViewport(0, 0, width, height);

        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        glUseProgram(shaderProgram);
        glUniform2f(locResolution, (float)width, (float)height);
        glUniform1f(locTime, (float)glfwGetTime());
        glUniform1f(locSpeed, speed);
        glUniform1i(locTheme, theme);

        glBindVertexArray(VAO);
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, 0);

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    glDeleteVertexArrays(1, &VAO);
    glDeleteBuffers(1, &VBO);
    glDeleteBuffers(1, &EBO);
    glDeleteProgram(shaderProgram);

    glfwTerminate();
    return 0;
}