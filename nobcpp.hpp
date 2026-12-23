#pragma once
// nobcpp - a single header C++ build tool in the spirit of tsoding's nob.h
//
// Bootstrap once with any C++20 compiler, afterwards the build script rebuilds itself:
//     c++ -std=c++20 -o nobcpp nobcpp.cpp        (Linux / MSYS2)
//     cl /nologo /std:c++20 /EHsc nobcpp.cpp     (MSVC developer prompt)
//
// Run `./nobcpp help` for the command line.
//
// How the parts fit together, in the order they appear in this file:
//
//     Utils, Console, Processes    strings, files, colored output, running commands
//     rebuild_self()               recompiles the build script when it changed
//     Flags, Toolchain             compiler independent settings -> command lines
//     Target                       what the build script declares: sources, flags, links
//     Cache, Job                   what earlier builds left behind; one command to run
//     Fetched, ImportedFlags       downloading dependencies, what CMake says about them
//     CommandLine                  commands, profiles, options of the build script
//     Profiles, Targets, Layout    what is built with which flags into which directory
//     Planner -> Executor          targets -> jobs with dependencies -> run in parallel
//     record_build(), Reporter     updates the Cache, prints diagnostics and statistics
//     Dependencies                 fetch(), cmake(), nobcpp(), pkg_config()
//     Build, Scope                 the API of the build script, and its commands

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <io.h>
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#if !defined(NOB_NO_POSIX_SPAWN) && defined(__has_include)
#if __has_include(<spawn.h>) && (!defined(__ANDROID__) || (defined(__ANDROID_API__) && __ANDROID_API__ >= 28))
#define NOB_HAS_POSIX_SPAWN 1
#include <spawn.h>
#endif
#endif
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

namespace nob
{

namespace fs = std::filesystem;
using SteadyClock = std::chrono::steady_clock;

// ----------------------------------------------------------------------------------
// Utils
// ----------------------------------------------------------------------------------

inline double seconds_since(SteadyClock::time_point start)
{
    return std::chrono::duration<double>(SteadyClock::now() - start).count();
}

// printf into a std::string.
#if defined(__GNUC__)
[[gnu::format(printf, 1, 2)]]
#endif
inline std::string strprintf(const char* format, ...)
{
    va_list args, again;
    va_start(args, format);
    va_copy(again, args);
    std::string out(static_cast<size_t>(std::max(0, std::vsnprintf(nullptr, 0, format, args))), '\0');
    std::vsnprintf(out.data(), out.size() + 1, format, again);
    va_end(again);
    va_end(args);
    return out;
}

inline std::string format_duration(double seconds)
{
    if (seconds < 0.001)
    {
        return strprintf("%.0fus", seconds * 1e6);
    }
    if (seconds < 1.0)
    {
        return strprintf("%.0fms", seconds * 1e3);
    }
    if (seconds < 60.0)
    {
        return strprintf("%.2fs", seconds);
    }
    int total = static_cast<int>(seconds + 0.5);
    return strprintf("%dm%02ds", total / 60, total % 60);
}

// "1 warning", "2 warnings"
inline std::string quantity(size_t count, const std::string& noun)
{
    return std::to_string(count) + " " + noun + (count == 1 ? "" : "s");
}

inline std::string str_lower(std::string s)
{
    for (char& c : s)
    {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

// "295 MB", "1.2 GB"
inline std::string format_memory(uint64_t bytes)
{
    const double mb = static_cast<double>(bytes) / (1 << 20);
    return mb < 1000 ? strprintf("%.0f MB", mb) : strprintf("%.1f GB", mb / 1024);
}

// "8G", "1.5 GB", "800m" -> bytes; nullopt if it isn't a size with a unit.
inline std::optional<uint64_t> parse_memory(const std::string& text)
{
    if (text.empty() || !std::isdigit(static_cast<unsigned char>(text[0])))
    {
        return std::nullopt;
    }
    char* end = nullptr;
    const double number = std::strtod(text.c_str(), &end);
    std::string unit = str_lower(end);
    unit.erase(0, unit.find_first_not_of(' '));
    for (const auto& [names, bytes] : {std::pair{std::set<std::string>{"m", "mb", "mib"}, 1 << 20},
                                       std::pair{std::set<std::string>{"g", "gb", "gib"}, 1 << 30}})
    {
        if (names.contains(unit) && number > 0 && number < 1e6)
        {
            return static_cast<uint64_t>(number * bytes);
        }
    }
    return std::nullopt;
}

inline void strip_cr(std::string& s)
{
    if (!s.empty() && s.back() == '\r')
    {
        s.pop_back();
    }
}

// Simple glob matcher supporting '*' (any chars) and '?' (single char).
inline bool glob_match(std::string_view pattern, std::string_view text)
{
    size_t p = 0, t = 0, star = std::string_view::npos, match = 0;
    while (t < text.size())
    {
        if (p < pattern.size() && (pattern[p] == '?' || pattern[p] == text[t]))
        {
            ++p;
            ++t;
        }
        else if (p < pattern.size() && pattern[p] == '*')
        {
            star = p++;
            match = t;
        }
        else if (star != std::string_view::npos)
        {
            p = star + 1;
            t = ++match;
        }
        else
        {
            return false;
        }
    }
    while (p < pattern.size() && pattern[p] == '*')
    {
        ++p;
    }
    return p == pattern.size();
}

// The parts of `s` between delimiters, without empty ones.
inline std::vector<std::string> split(const std::string& s, char delim)
{
    std::vector<std::string> parts;
    std::string item;
    std::istringstream ss(s);
    while (std::getline(ss, item, delim))
    {
        if (!item.empty())
        {
            parts.push_back(item);
        }
    }
    return parts;
}

// The lines of a text without their line endings (\n or \r\n).
inline std::vector<std::string> split_lines(const std::string& text)
{
    std::vector<std::string> lines;
    std::istringstream ss(text);
    for (std::string line; std::getline(ss, line);)
    {
        strip_cr(line);
        lines.push_back(std::move(line));
    }
    return lines;
}

inline std::string join(const std::vector<std::string>& parts, const std::string& sep)
{
    std::string out;
    for (size_t i = 0; i < parts.size(); ++i)
    {
        if (i != 0)
        {
            out += sep;
        }
        out += parts[i];
    }
    return out;
}

template <typename T> void append(std::vector<T>& dst, const std::vector<T>& src)
{
    dst.insert(dst.end(), src.begin(), src.end());
}

template <typename T> bool contains(const std::vector<T>& values, const T& value)
{
    return std::find(values.begin(), values.end(), value) != values.end();
}

// Stable across runs and platforms (unlike std::hash), used to detect flag changes.
inline uint64_t hash_args(const std::vector<std::string>& args)
{
    uint64_t h = 1469598103934665603ull;
    for (const auto& arg : args)
    {
        for (unsigned char c : arg)
        {
            h = (h ^ c) * 1099511628211ull;
        }
        h = (h ^ 0xffu) * 1099511628211ull;
    }
    return h;
}

// A hash as 16 hex digits, for file names.
inline std::string hex64(uint64_t h)
{
    return strprintf("%016llx", static_cast<unsigned long long>(h));
}

// Removes CSI (colors) and OSC (hyperlinks) escape sequences.
inline std::string strip_ansi(std::string_view s)
{
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i)
    {
        if (s[i] == '\x1b' && i + 1 < s.size() && s[i + 1] == '[')
        {
            i += 2;
            while (i < s.size() && !(s[i] >= 0x40 && s[i] <= 0x7e))
            {
                ++i;
            }
        }
        else if (s[i] == '\x1b' && i + 1 < s.size() && s[i + 1] == ']')
        {
            i += 2;
            while (i < s.size() && s[i] != '\a' && !(s[i] == '\x1b' && i + 1 < s.size()))
            {
                ++i;
            }
            if (i < s.size() && s[i] == '\x1b')
            {
                ++i;
            }
        }
        else
        {
            out += s[i];
        }
    }
    return out;
}

inline std::string json_escape(std::string_view s)
{
    constexpr std::string_view special = "\"\\\n\t\r";
    constexpr std::string_view letters = "\"\\ntr";
    std::string out;
    for (char c : s)
    {
        if (static_cast<unsigned char>(c) >= 0x20 && c != '"' && c != '\\')
        {
            out += c; // nearly all of them: every build writes all commands
        }
        else if (size_t i = special.find(c); i != std::string_view::npos)
        {
            out += '\\';
            out += letters[i];
        }
        else
        {
            out += strprintf("\\u%04x", c);
        }
    }
    return out;
}

// Replaces everything that doesn't belong into a file name by '_'.
inline std::string file_name_from(std::string s)
{
    for (char& c : s)
    {
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '+' && c != '-' && c != '.')
        {
            c = '_';
        }
    }
    return s;
}

// The value of an environment variable, "" if it is not set.
inline std::string env_var(const char* name)
{
    const char* value = std::getenv(name);
    return value ? value : "";
}

inline void set_env(const char* name, const char* value)
{
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

inline std::string display_path(const fs::path& p)
{
    return p.lexically_normal().generic_string();
}

inline std::string absolute_path(const fs::path& p)
{
    std::error_code ec;
    const fs::path absolute = fs::absolute(p, ec);
    return (ec ? p : absolute).lexically_normal().generic_string();
}

// last_write_time without exceptions: a missing file simply has no time.
inline std::optional<fs::file_time_type> file_mtime(const fs::path& p)
{
    std::error_code ec;
    auto t = fs::last_write_time(p, ec);
    if (ec)
    {
        return std::nullopt;
    }
    return t;
}

inline int64_t file_clock_now()
{
    return fs::file_time_type::clock::now().time_since_epoch().count();
}

inline std::optional<std::string> read_file(const fs::path& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
    {
        return std::nullopt;
    }
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// Writes a file and moves it into place, so a crash never leaves a half written one.
inline void write_file_atomic(const fs::path& path, const std::string& content)
{
    std::error_code ec;
    if (path.has_parent_path())
    {
        fs::create_directories(path.parent_path(), ec);
    }
    fs::path tmp = path.string() + ".tmp";
    std::ofstream(tmp, std::ios::trunc) << content;
    fs::rename(tmp, path, ec);
}

// All files below `dir` (only directly in it if not `recursive`) that `accept` wants, sorted.
inline std::vector<fs::path> list_files(const fs::path& dir, bool recursive, std::error_code& ec,
                                        const std::function<bool(const fs::path&)>& accept = {})
{
    std::vector<fs::path> found;
    for (fs::recursive_directory_iterator it(dir, ec), end; it != end; ++it)
    {
        if (!recursive)
        {
            it.disable_recursion_pending();
        }
        if (it->is_regular_file() && (!accept || accept(it->path())))
        {
            found.push_back(it->path().lexically_normal());
        }
    }
    std::sort(found.begin(), found.end());
    return found;
}

inline std::vector<fs::path> find_files_all(const fs::path& dir)
{
    std::error_code ec;
    return list_files(dir, true, ec);
}

// Files below `dir` with one of the extensions (".vert", ".frag"), sorted.
inline std::vector<fs::path> find_files(const fs::path& dir, const std::set<std::string>& extensions,
                                        bool recursive = true)
{
    std::error_code ec;
    return list_files(dir, recursive, ec,
                      [&](const fs::path& p) { return extensions.contains(p.extension().string()); });
}

// ----------------------------------------------------------------------------------
// Console: every line of output goes through here, so nothing interleaves and the
// progress bar can be redrawn below whatever was printed.
// ----------------------------------------------------------------------------------

enum class ColorMode
{
    Auto,
    Always,
    Never
};

class Console
{
  public:
    static Console& get()
    {
        static Console console;
        return console;
    }

    void configure(ColorMode mode)
    {
        if (mode == ColorMode::Always)
        {
            color_ = true;
        }
        else if (mode == ColorMode::Never)
        {
            color_ = false;
        }
        else
        {
            const char* no_color = std::getenv("NO_COLOR");
            const char* force = std::getenv("CLICOLOR_FORCE");
            const char* term = std::getenv("TERM");
            color_ = (tty_ && !(no_color && *no_color) && !(term && std::string_view(term) == "dumb")) ||
                     (force && std::string_view(force) != "0");
        }
    }

    bool tty() const
    {
        return tty_;
    }

    bool color() const
    {
        return color_;
    }

    int width() const
    {
#ifdef _WIN32
        CONSOLE_SCREEN_BUFFER_INFO info;
        if (GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &info))
        {
            return info.srWindow.Right - info.srWindow.Left + 1;
        }
#else
        winsize ws{};
        if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0)
        {
            return ws.ws_col;
        }
#endif
        return 80;
    }

    std::string paint(std::string_view codes, std::string_view text) const
    {
        if (!color_)
        {
            return std::string(text);
        }
        return "\x1b[" + std::string(codes) + "m" + std::string(text) + "\x1b[0m";
    }
    std::string bold(std::string_view t) const
    {
        return paint("1", t);
    }
    std::string dim(std::string_view t) const
    {
        return paint("2", t);
    }
    std::string red(std::string_view t) const
    {
        return paint("1;31", t);
    }
    std::string green(std::string_view t) const
    {
        return paint("1;32", t);
    }
    std::string yellow(std::string_view t) const
    {
        return paint("1;33", t);
    }
    std::string cyan(std::string_view t) const
    {
        return paint("36", t);
    }
    std::string blue(std::string_view t) const
    {
        return paint("1;34", t);
    }

    // Atomically prints `text` above the status line.
    void print(std::string_view text)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        erase_status();
        write_raw(text);
        draw_status();
        std::fflush(stdout);
    }

    void println(std::string_view text)
    {
        print(std::string(text) + "\n");
    }

    void error(std::string_view text)
    {
        println(red("error: ") + std::string(text));
    }

    void warning(std::string_view text)
    {
        println(yellow("warning: ") + std::string(text));
    }

    void set_status(std::string status)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        status_ = std::move(status);
        draw_status();
        std::fflush(stdout);
    }

    void clear_status()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        erase_status();
        std::fflush(stdout);
        status_.clear();
    }

    // Cuts a string to `width` visible characters, skipping escape codes and
    // counting UTF-8 code points.
    static std::string truncate_visible(std::string_view s, int width)
    {
        std::string out;
        int visible = 0;
        for (size_t i = 0; i < s.size(); ++i)
        {
            if (s[i] == '\x1b')
            {
                size_t j = i + 1;
                while (j < s.size() && !(s[j] >= 0x40 && s[j] <= 0x7e && j > i + 1))
                {
                    ++j;
                }
                out.append(s.substr(i, j - i + 1));
                i = j;
                continue;
            }
            bool continuation = (static_cast<unsigned char>(s[i]) & 0xc0) == 0x80;
            if (!continuation)
            {
                if (visible == width)
                {
                    break;
                }
                ++visible;
            }
            out += s[i];
        }
        return out;
    }

  private:
    Console()
    {
#ifdef _WIN32
        HANDLE out = GetStdHandle(STD_OUTPUT_HANDLE);
        DWORD mode = 0;
        if (_isatty(_fileno(stdout)) && GetConsoleMode(out, &mode))
        {
            tty_ = SetConsoleMode(out, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0;
            SetConsoleOutputCP(CP_UTF8);
        }
#else
        tty_ = isatty(STDOUT_FILENO) != 0;
#endif
        configure(ColorMode::Auto);
    }

    void write_raw(std::string_view text)
    {
        std::fwrite(text.data(), 1, text.size(), stdout);
    }

    void erase_status()
    {
        if (status_shown_)
        {
            write_raw("\r\x1b[2K");
            status_shown_ = false;
        }
    }

    void draw_status()
    {
        if (!tty_ || status_.empty())
        {
            return;
        }
        write_raw("\r\x1b[2K");
        write_raw(truncate_visible(status_, width() - 1));
        if (color_)
        {
            write_raw("\x1b[0m");
        }
        status_shown_ = true;
    }

    std::mutex mutex_;
    std::string status_;
    bool status_shown_ = false;
    bool tty_ = false;
    bool color_ = false;
};

inline Console& console()
{
    return Console::get();
}

// ----------------------------------------------------------------------------------
// Processes
// ----------------------------------------------------------------------------------

struct ProcessResult
{
    int exit_code = -1;
    std::string output; // stdout and stderr merged, in the order they were written
    bool started = false;
    // Peak memory of the largest process it consisted of (on Windows: of all together), in
    // bytes. 0 if unknown.
    uint64_t peak_memory = 0;
};

// Memory that new processes can use right now without pushing others into swap, and the
// free swap space. Null where nobcpp can't tell (macOS).
struct FreeMemory
{
    uint64_t ram = 0;
    uint64_t swap = 0;
};

inline std::optional<FreeMemory> free_memory()
{
#ifdef _WIN32
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status))
    {
        return std::nullopt;
    }
    const uint64_t swap =
        status.ullAvailPageFile > status.ullAvailPhys ? status.ullAvailPageFile - status.ullAvailPhys : 0;
    return FreeMemory{status.ullAvailPhys, swap};
#else
    std::ifstream in("/proc/meminfo"); // "MemAvailable:   10479616 kB"
    FreeMemory memory;
    std::string name;
    uint64_t kilobytes = 0;
    while (in >> name >> kilobytes)
    {
        if (name == "MemAvailable:")
        {
            memory.ram = kilobytes * 1024;
        }
        else if (name == "SwapFree:")
        {
            memory.swap = kilobytes * 1024;
        }
        in.ignore(100, '\n');
    }
    return memory.ram > 0 ? std::optional(memory) : std::nullopt;
#endif
}

// Pipes must not leak into children spawned concurrently by other threads, otherwise
// a job's output pipe only reaches EOF once unrelated jobs exit. Pipe creation and
// spawning are therefore serialized.
inline std::mutex& spawn_mutex()
{
    static std::mutex m;
    return m;
}

#ifdef _WIN32

inline std::string quote_arg_windows(const std::string& arg)
{
    if (!arg.empty() && arg.find_first_of(" \t\n\v\"") == std::string::npos)
    {
        return arg;
    }
    std::string out = "\"";
    for (size_t i = 0;; ++i)
    {
        size_t backslashes = 0;
        while (i < arg.size() && arg[i] == '\\')
        {
            ++i;
            ++backslashes;
        }
        if (i == arg.size())
        {
            out.append(backslashes * 2, '\\');
            break;
        }
        if (arg[i] == '"')
        {
            out.append(backslashes * 2 + 1, '\\');
        }
        else
        {
            out.append(backslashes, '\\');
        }
        out += arg[i];
    }
    out += '"';
    return out;
}

inline std::string windows_command_line(const std::vector<std::string>& args)
{
    std::string cmdline;
    for (size_t i = 0; i < args.size(); ++i)
    {
        if (i != 0)
        {
            cmdline += ' ';
        }
        cmdline += quote_arg_windows(args[i]);
    }
    return cmdline;
}

inline std::string last_error_message()
{
    char buf[512] = {0};
    FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, GetLastError(), 0, buf,
                   sizeof(buf), nullptr);
    return buf;
}

// Waits for a child to exit and returns its exit code.
inline int wait_for_exit(const PROCESS_INFORMATION& pi)
{
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    return static_cast<int>(code);
}

inline ProcessResult run_capture(const std::vector<std::string>& args, const fs::path& cwd = {})
{
    std::string cmdline = windows_command_line(args);
    std::string cwd_str = cwd.empty() ? std::string() : cwd.string();
    SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE read_end = nullptr, write_end = nullptr;
    PROCESS_INFORMATION pi{};
    BOOL ok = FALSE;
    {
        std::lock_guard<std::mutex> lock(spawn_mutex());
        if (!CreatePipe(&read_end, &write_end, &sa, 0))
        {
            return {-1, "CreatePipe failed: " + last_error_message(), false};
        }
        SetHandleInformation(read_end, HANDLE_FLAG_INHERIT, 0);
        HANDLE nul =
            CreateFileA("NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
        STARTUPINFOA si{};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = nul;
        si.hStdOutput = write_end;
        si.hStdError = write_end;
        ok = CreateProcessA(nullptr, cmdline.data(), nullptr, nullptr, TRUE, CREATE_SUSPENDED, nullptr,
                            cwd_str.empty() ? nullptr : cwd_str.c_str(), &si, &pi);
        CloseHandle(write_end);
        if (nul != INVALID_HANDLE_VALUE)
        {
            CloseHandle(nul);
        }
    }
    if (!ok)
    {
        std::string msg = "failed to start '" + args[0] + "': " + last_error_message();
        CloseHandle(read_end);
        return {127, msg, false};
    }
    // a job object measures the memory of the process and all processes it starts
    HANDLE job = CreateJobObjectA(nullptr, nullptr);
    if (job)
    {
        AssignProcessToJobObject(job, pi.hProcess);
    }
    ResumeThread(pi.hThread);

    ProcessResult result;
    result.started = true;
    char buffer[4096];
    DWORD count = 0;
    while (ReadFile(read_end, buffer, sizeof(buffer), &count, nullptr) && count > 0)
    {
        result.output.append(buffer, count);
    }
    CloseHandle(read_end);
    result.exit_code = wait_for_exit(pi);
    if (job)
    {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
        if (QueryInformationJobObject(job, JobObjectExtendedLimitInformation, &info, sizeof(info), nullptr))
        {
            result.peak_memory = info.PeakJobMemoryUsed;
        }
        CloseHandle(job);
    }
    return result;
}

// Runs with inherited stdin/stdout/stderr, for running the built program.
inline int run_interactive(const std::vector<std::string>& args)
{
    std::string cmdline = windows_command_line(args);
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessA(nullptr, cmdline.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi))
    {
        console().error("failed to start '" + args[0] + "': " + last_error_message());
        return 127;
    }
    return wait_for_exit(pi);
}

#else

inline std::vector<char*> make_argv(const std::vector<std::string>& args)
{
    std::vector<char*> argv;
    for (const auto& arg : args)
    {
        argv.push_back(const_cast<char*>(arg.c_str()));
    }
    argv.push_back(nullptr);
    return argv;
}

// Waits for a child to exit and returns its exit code. If a signal killed it, that is
// 128 + the signal, explained in `output`.
inline int wait_for_exit(pid_t pid, std::string& output, uint64_t* peak_memory = nullptr)
{
    int status = 0;
    struct rusage usage
    {
    };
    while (wait4(pid, &status, 0, &usage) == -1 && errno == EINTR)
    {
    }
    if (peak_memory)
    {
#ifdef __APPLE__
        const int unit = 1;
#else
        const int unit = 1024;
#endif
        // includes the processes the child waited for: g++ itself is small, its cc1plus is not
        *peak_memory = static_cast<uint64_t>(usage.ru_maxrss) * unit;
    }
    if (WIFEXITED(status))
    {
        return WEXITSTATUS(status);
    }
    if (WIFSIGNALED(status))
    {
        const int signal = WTERMSIG(status);
        output += "\nprocess killed by signal " + std::to_string(signal) + " (" + strsignal(signal) + ")\n";
        return 128 + signal;
    }
    return 1;
}

// read() that continues when a signal interrupts it.
inline ssize_t read_some(int fd, void* buffer, size_t size)
{
    ssize_t count = 0;
    do
    {
        count = read(fd, buffer, size);
    } while (count == -1 && errno == EINTR);
    return count;
}

// Spawns a process and returns 0 or the errno why it couldn't be started. When
// `out_fd >= 0`, redirects stdout and stderr there. Uses posix_spawnp when available (and
// no cwd override is needed), otherwise falls back to fork + execvp with an FD_CLOEXEC pipe
// so exec failures report the exact errno (needed e.g. on Android/Termux below API 28, or
// when switching working directories).
inline int spawn_process(pid_t& pid, const std::vector<char*>& argv, int out_fd, const fs::path& cwd = {})
{
#ifdef NOB_HAS_POSIX_SPAWN
    if (cwd.empty())
    {
        if (out_fd >= 0)
        {
            posix_spawn_file_actions_t actions;
            posix_spawn_file_actions_init(&actions);
            posix_spawn_file_actions_adddup2(&actions, out_fd, STDOUT_FILENO);
            posix_spawn_file_actions_adddup2(&actions, out_fd, STDERR_FILENO);
            int err = posix_spawnp(&pid, argv[0], &actions, nullptr, argv.data(), environ);
            posix_spawn_file_actions_destroy(&actions);
            return err;
        }
        return posix_spawnp(&pid, argv[0], nullptr, nullptr, argv.data(), environ);
    }
#endif
    int err_pipe[2];
    if (pipe(err_pipe) != 0)
    {
        return errno;
    }
    fcntl(err_pipe[0], F_SETFD, FD_CLOEXEC);
    fcntl(err_pipe[1], F_SETFD, FD_CLOEXEC);
    pid_t child = fork();
    if (child < 0)
    {
        int e = errno;
        close(err_pipe[0]);
        close(err_pipe[1]);
        return e;
    }
    if (child == 0)
    {
        close(err_pipe[0]);
        if (out_fd >= 0)
        {
            dup2(out_fd, STDOUT_FILENO);
            dup2(out_fd, STDERR_FILENO);
        }
        if (cwd.empty() || chdir(cwd.c_str()) == 0)
        {
            execvp(argv[0], argv.data());
        }
        // still here: chdir or execvp failed, tell the parent why
        int e = errno;
        ssize_t ignored = write(err_pipe[1], &e, sizeof(e));
        (void)ignored;
        _exit(127);
    }
    close(err_pipe[1]);
    int child_err = 0;
    const bool failed = read_some(err_pipe[0], &child_err, sizeof(child_err)) == sizeof(child_err);
    close(err_pipe[0]);
    if (failed)
    {
        std::string ignored;
        wait_for_exit(child, ignored);
        return child_err;
    }
    pid = child;
    return 0;
}

inline ProcessResult run_capture(const std::vector<std::string>& args, const fs::path& cwd = {})
{
    std::vector<char*> argv = make_argv(args);
    int fds[2];
    pid_t pid = 0;
    int err = 0;
    {
        std::lock_guard<std::mutex> lock(spawn_mutex());
        if (pipe(fds) != 0)
        {
            return {-1, std::string("pipe failed: ") + std::strerror(errno), false};
        }
        fcntl(fds[0], F_SETFD, FD_CLOEXEC);
        fcntl(fds[1], F_SETFD, FD_CLOEXEC);
        err = spawn_process(pid, argv, fds[1], cwd);
        close(fds[1]);
    }
    if (err != 0)
    {
        close(fds[0]);
        return {127, "failed to start '" + args[0] + "': " + std::strerror(err), false};
    }

    ProcessResult result;
    result.started = true;
    char buffer[4096];
    for (ssize_t count; (count = read_some(fds[0], buffer, sizeof(buffer))) > 0;)
    {
        result.output.append(buffer, static_cast<size_t>(count));
    }
    close(fds[0]);
    result.exit_code = wait_for_exit(pid, result.output, &result.peak_memory);
    return result;
}

inline int run_interactive(const std::vector<std::string>& args)
{
    std::vector<char*> argv = make_argv(args);
    pid_t pid = 0;
    int err = 0;
    {
        std::lock_guard<std::mutex> lock(spawn_mutex());
        err = spawn_process(pid, argv, -1);
    }
    if (err != 0)
    {
        console().error("failed to start '" + args[0] + "': " + std::strerror(err));
        return 127;
    }
    std::string message;
    int code = wait_for_exit(pid, message);
    if (!message.empty())
    {
        console().print(message);
    }
    return code;
}

#endif

// ----------------------------------------------------------------------------------
// Rebuild self
// ----------------------------------------------------------------------------------

inline std::string& self_source_path()
{
    static std::string path;
    return path;
}

inline fs::path self_exe_path(const char* argv0)
{
    std::error_code ec;
#ifdef _WIN32
    char buf[MAX_PATH * 4];
    DWORD len = GetModuleFileNameA(nullptr, buf, sizeof(buf));
    if (len > 0 && len < sizeof(buf))
    {
        return fs::path(std::string(buf, len));
    }
#elif defined(__linux__)
    fs::path p = fs::read_symlink("/proc/self/exe", ec);
    if (!ec)
    {
        return p;
    }
#endif
    fs::path p2 = fs::absolute(argv0, ec);
    return ec ? fs::path(argv0) : p2;
}

// The compiler used to rebuild the build script itself. Defaults to the compiler
// family that built the currently running binary. Override with -DNOBCPP_SELF_CXX=...
inline std::vector<std::string> self_compile_command(const std::string& src, const std::string& out)
{
#if defined(NOBCPP_SELF_CXX)
    const std::string cxx = NOBCPP_SELF_CXX;
#elif defined(_MSC_VER) && defined(__clang__)
    const std::string cxx = "clang-cl";
#elif defined(_MSC_VER)
    const std::string cxx = "cl";
#elif defined(__clang__)
    const std::string cxx = "clang++";
#else
    const std::string cxx = "g++";
#endif
#if defined(_MSC_VER)
    std::string obj = (fs::path(out).parent_path() / fs::path(out).stem()).string() + ".obj";
    return {cxx, "/nologo", "/std:c++20", "/EHsc", "/Fo" + obj, "/Fe" + out, src};
#else
    // unoptimized: it only starts processes, and every edit of the script is a rebuild
    return {cxx, "-std=c++20", "-O0", "-Wall", "-Wextra", "-pthread", "-o", out, src};
#endif
}

// Where the build script's source is. __FILE__ is baked into the binary when it is
// compiled (absolute after a self-rebuild), so it would still point into the original
// checkout after the folder was copied or moved. Only its file name is trusted: the
// source is looked up next to the running binary first, then relative to the current
// directory, and only then at the compiled in path.
inline fs::path find_self_source(const std::string& source_filename, const fs::path& bin)
{
    std::error_code ec;
    fs::path compiled_in(source_filename);
    std::vector<fs::path> candidates = {bin.parent_path() / compiled_in.filename()};
    if (compiled_in.is_relative())
    {
        candidates.push_back(fs::current_path(ec) / compiled_in);
    }
    candidates.push_back(compiled_in);
    for (const auto& c : candidates)
    {
        if (fs::is_regular_file(c, ec))
        {
            return fs::absolute(c, ec).lexically_normal();
        }
    }
    return fs::absolute(compiled_in, ec);
}

// Recompiles and restarts the build script if its source (or `deps`, relative to the
// source's directory) is newer than the running binary.
inline void rebuild_self(const std::string& source_filename, int argc, char** argv,
                         const std::vector<std::string>& deps = {})
{
    std::error_code ec;
    fs::path bin = self_exe_path(argv[0]);
    fs::path src = find_self_source(source_filename, bin);
    self_source_path() = src.string();
    fs::path old_bin = bin.string() + ".old";
    fs::remove(old_bin, ec); // leftover from the previous rebuild (locked on Windows)

    // Guards against endless rebuild loops, e.g. caused by timestamps in the future.
    if (!env_var("NOBCPP_REBUILT").empty())
    {
        set_env("NOBCPP_REBUILT", "");
        return;
    }

    auto bin_time = file_mtime(bin);
    auto src_time = file_mtime(src);
    if (!src_time)
    {
        console().warning("build script source '" + src.string() + "' not found, skipping self-rebuild");
        return;
    }
    if (*src_time > fs::file_time_type::clock::now())
    {
        console().warning("'" + src.string() + "' has a modification time in the future, " +
                          "the build script will be rebuilt on every run");
    }
    bool needs_rebuild = !bin_time || *src_time > *bin_time;
    for (const auto& dep : deps)
    {
        fs::path dep_path = src.parent_path() / dep;
        auto dep_time = file_mtime(dep_path);
        if (!dep_time)
        {
            console().warning("build script dependency '" + dep_path.string() + "' not found");
        }
        else if (bin_time && *dep_time > *bin_time)
        {
            needs_rebuild = true;
        }
    }
    if (!needs_rebuild)
    {
        return;
    }

    console().println(console().cyan("nobcpp:") + " build script changed, rebuilding " + display_path(bin.filename()) +
                      "...");
    // Renaming works even while the binary is running (also on Windows), and lets us
    // restore it if compilation fails.
    fs::rename(bin, old_bin, ec);
    bool moved = !ec;
    auto cmd = self_compile_command(src.string(), bin.string());
    ProcessResult result = run_capture(cmd);
    if (!result.output.empty())
    {
        console().print(result.output);
    }
    if (result.exit_code != 0)
    {
        if (moved)
        {
            fs::remove(bin, ec);
            fs::rename(old_bin, bin, ec);
        }
        console().error("rebuilding the build script failed: " + join(cmd, " "));
        std::exit(1);
    }

    std::vector<std::string> args = {bin.string()};
    args.insert(args.end(), argv + 1, argv + argc);
    set_env("NOBCPP_REBUILT", "1");
#ifdef _WIN32
    std::exit(run_interactive(args));
#else
    std::vector<char*> new_argv = make_argv(args);
    execv(new_argv[0], new_argv.data());
    console().error(std::string("execv failed: ") + std::strerror(errno));
    std::exit(1);
#endif
}

// ----------------------------------------------------------------------------------
// Flags and profiles (compiler independent)
// ----------------------------------------------------------------------------------

enum class Opt
{
    O0,
    Og,
    O1,
    O2,
    O3,
    Os
};

enum class Warnings
{
    Off,
    On,   // -Wall      | /W3
    Extra // -Wall -Wextra -Wpedantic | /W4
};

// Compiler independent build settings. Unset optionals mean "compiler default".
// Raw `compile_flags`/`link_flags` are passed through unchanged, check
// Build::toolchain().family if you need compiler specific ones.
// Members are declared in the order designated initializers have to use.
struct Flags
{
    std::optional<int> std{};   // C++ sources: 17, 20, 23, ...
    std::optional<int> c_std{}; // C sources: 99, 11, 17, 23 (default: whatever the compiler defaults to)
    std::optional<Opt> opt{};
    std::optional<bool> debug_info{};
    std::optional<Warnings> warnings{};
    std::optional<bool> werror{};
    std::optional<bool> lto{};
    std::optional<bool> sanitize{};     // false: ignore `sanitizers` (e.g. skip ASan on third party libs)
    std::vector<std::string> defines{}; // "NDEBUG", "VERSION=3"
    std::vector<std::string> include_dirs{};
    std::vector<std::string> system_include_dirs{}; // warnings in these headers are hidden
    std::vector<std::string> sanitizers{};          // "address", "undefined", "thread", ...
    std::vector<std::string> libs{};                // system libraries: "m" -> -lm / m.lib
    std::vector<std::string> compile_flags{};
    std::vector<std::string> link_flags{};

    // Values of `other` win, lists are appended.
    void merge(const Flags& other)
    {
        auto override_with = [](auto& value, const auto& other_value) {
            if (other_value)
            {
                value = other_value;
            }
        };
        override_with(std, other.std);
        override_with(c_std, other.c_std);
        override_with(opt, other.opt);
        override_with(debug_info, other.debug_info);
        override_with(warnings, other.warnings);
        override_with(werror, other.werror);
        override_with(lto, other.lto);
        override_with(sanitize, other.sanitize);
        append(defines, other.defines);
        append(include_dirs, other.include_dirs);
        append(system_include_dirs, other.system_include_dirs);
        append(sanitizers, other.sanitizers);
        append(libs, other.libs);
        append(compile_flags, other.compile_flags);
        append(link_flags, other.link_flags);
    }
};

using Profile = Flags;

// ----------------------------------------------------------------------------------
// Toolchain
// ----------------------------------------------------------------------------------

enum class Kind
{
    Executable,
    StaticLib,
    SharedLib,
    HeaderOnly // nothing to build, only passes its public flags to dependents
};

enum class Family
{
    Gcc,
    Clang,
    Msvc,   // cl.exe
    ClangCl // clang-cl.exe, msvc compatible command line
};

inline const char* family_name(Family family)
{
    switch (family)
    {
    case Family::Gcc:
        return "gcc";
    case Family::Clang:
        return "clang";
    case Family::Msvc:
        return "msvc";
    case Family::ClangCl:
        return "clang-cl";
    }
    return "?";
}

#if defined(_WIN32) || defined(__CYGWIN__)
inline constexpr bool target_windows = true;
#else
inline constexpr bool target_windows = false;
#endif
#if defined(__APPLE__)
inline constexpr bool target_apple = true;
#else
inline constexpr bool target_apple = false;
#endif

inline void warn_once(const std::string& message)
{
    static std::mutex m;
    static std::set<std::string> seen;
    std::lock_guard<std::mutex> lock(m);
    if (seen.insert(message).second)
    {
        console().warning(message);
    }
}

// Flags that matter when compiling and when linking (gcc/clang): given as a compile flag
// they are put on the link line as well.
inline bool compile_and_link_flag(const std::string& a)
{
    return a.starts_with("-fopenmp") || a == "-pthread" || a.starts_with("-fsanitize") ||
           a.starts_with("-fno-sanitize") || a.starts_with("-flto") || a.starts_with("-stdlib=") || a == "-m32" ||
           a == "-m64" || a == "--coverage" || a == "-fprofile-arcs" || a.starts_with("-fprofile-generate") ||
           a.starts_with("-fprofile-use");
}

// Flags in `compile_flags` that only C++ knows: C sources of the same target are compiled
// without them, compilers warn about them or reject them.
inline bool cxx_only_flag(const std::string& a)
{
    static const std::set<std::string> flags = {"-fno-rtti",
                                                "-frtti",
                                                "-fpermissive",
                                                "-fvisibility-inlines-hidden",
                                                "-fconcepts",
                                                "-fcoroutines",
                                                "-fchar8_t",
                                                "-fno-char8_t",
                                                "-Weffc++",
                                                "-Wold-style-cast",
                                                "-Wuseless-cast",
                                                "-Woverloaded-virtual",
                                                "-Wreorder",
                                                "-Wnon-virtual-dtor",
                                                "-Wsuggest-override",
                                                "-fno-threadsafe-statics",
                                                "/GR",
                                                "/GR-"};
    return flags.contains(a) || a.starts_with("-std=c++") || a.starts_with("-std=gnu++") || a.starts_with("/std:c++") ||
           a.starts_with("-stdlib=") || a.starts_with("-ftemplate-") || a.starts_with("/EH") ||
           a.starts_with("/Zc:__cplusplus");
}

// Removes repeated switches (-fopenmp from the script and from OpenBLAS, the same -D or
// -isystem from two libraries). Only flags known to stand alone are touched, everything
// else (libraries, files, -Wl,..., options with a separate value like "-z now") keeps
// its order and repetitions: the linker depends on them.
inline std::vector<std::string> dedupe_flags(const std::vector<std::string>& args)
{
    auto standalone = [](const std::string& a) {
        if (a.starts_with("-Wl,") || a.starts_with("-Wa,") || a.starts_with("-Wp,"))
        {
            return false;
        }
        bool gcc = a.starts_with("-f") || a.starts_with("-W") || a.starts_with("-m") || a.starts_with("-O") ||
                   a.starts_with("-g") || a.starts_with("-std=") || a == "-pthread" || a == "-c" || a == "-MMD" ||
                   a == "-MD" || a == "-shared" || (a.size() > 2 && (a.starts_with("-D") || a.starts_with("-I")));
        // msvc options carry their value in the same token; /link starts the linker part
        bool msvc = a.size() > 1 && a[0] == '/' && a.find('/', 1) == std::string::npos && a != "/link";
        return gcc || msvc;
    };
    std::vector<std::string> out;
    std::set<std::string> seen;
    for (size_t i = 0; i < args.size(); ++i)
    {
        const std::string& a = args[i];
        if ((a == "-isystem" || a == "/external:I" || a == "-I" || a == "-D") && i + 1 < args.size())
        {
            if (seen.insert(a + '\n' + args[i + 1]).second)
            {
                out.push_back(a);
                out.push_back(args[i + 1]);
            }
            ++i;
            continue;
        }
        if (standalone(a) && !seen.insert(a).second)
        {
            continue;
        }
        out.push_back(a);
    }
    return out;
}

inline std::string gcc_opt_flag(Opt opt)
{
    const char* flags[] = {"-O0", "-Og", "-O1", "-O2", "-O3", "-Os"};
    return flags[static_cast<int>(opt)];
}

// Defines and include directories in gcc syntax.
inline void append_gcc_preprocessor_flags(std::vector<std::string>& cmd, const Flags& f)
{
    for (const auto& d : f.defines)
    {
        cmd.push_back("-D" + d);
    }
    for (const auto& i : f.include_dirs)
    {
        cmd.push_back("-I" + i);
    }
    for (const auto& i : f.system_include_dirs)
    {
        append(cmd, {"-isystem", i});
    }
}

inline bool is_c_source(const fs::path& p)
{
    return p.extension() == ".c";
}

struct Toolchain
{
    std::vector<std::string> cxx;         // optional launcher (e.g. ccache) + compiler
    std::vector<std::string> extra_flags; // flags passed inside CXX / --cxx, e.g. -stdlib=libc++
    std::string ar;
    Family family = Family::Gcc;
    std::string version;

    // What every compile and link command starts with.
    std::vector<std::string> base_command() const
    {
        std::vector<std::string> cmd = cxx;
        append(cmd, extra_flags);
        return cmd;
    }

    std::string full_cxx_spec() const
    {
        return join(base_command(), " ");
    }

    bool msvc_like() const
    {
        return family == Family::Msvc || family == Family::ClangCl;
    }

    std::string obj_ext() const
    {
        return msvc_like() ? ".obj" : ".o";
    }

    // Whether a link flag may be a file (a library, an object) and not an option.
    bool is_link_file(const std::string& flag) const
    {
        const bool msvc_option = msvc_like() && flag.starts_with('/') && flag.find('/', 1) == std::string::npos;
        return !flag.empty() && flag[0] != '-' && !msvc_option; // "/DEBUG", but not "/opt/lib.a"
    }

    std::string std_flag(int std) const
    {
        if (msvc_like())
        {
            return std > 20 ? "/std:c++latest" : "/std:c++" + std::to_string(std);
        }
        return "-std=c++" + std::to_string(std);
    }

    std::string c_std_flag(int std) const
    {
        if (msvc_like())
        {
            if (std == 11 || std == 17)
            {
                return "/std:c" + std::to_string(std);
            }
            return std == 23 ? "/std:clatest" : ""; // no C99 mode, but the default accepts most of it
        }
        return "-std=c" + std::to_string(std);
    }

    std::string output_name(const std::string& name, Kind kind) const
    {
        switch (kind)
        {
        case Kind::Executable:
            return name + (target_windows ? ".exe" : "");
        case Kind::StaticLib:
            return msvc_like() ? name + ".lib" : "lib" + name + ".a";
        case Kind::SharedLib:
            if (msvc_like())
            {
                return name + ".dll";
            }
            if (target_windows)
            {
                return "lib" + name + ".dll";
            }
            if (target_apple)
            {
                return "lib" + name + ".dylib";
            }
            return "lib" + name + ".so";
        case Kind::HeaderOnly:
            return "";
        }
        return name;
    }

    // Not part of the command hash or compile_commands.json.
    std::vector<std::string> color_flags() const
    {
        switch (family)
        {
        case Family::Gcc:
            return {"-fdiagnostics-color=always"};
        case Family::Clang:
            if (target_windows)
            {
                return {"-fcolor-diagnostics", "-fansi-escape-codes"};
            }
            return {"-fcolor-diagnostics"};
        case Family::ClangCl:
            return {"-fcolor-diagnostics", "-fansi-escape-codes"};
        case Family::Msvc:
            return {};
        }
        return {};
    }

    std::vector<std::string> sanitizers(const Flags& f) const
    {
        if (f.sanitizers.empty() || !f.sanitize.value_or(true))
        {
            return {};
        }
        if (family == Family::Msvc)
        {
            std::vector<std::string> out;
            for (const auto& s : f.sanitizers)
            {
                if (s == "address")
                {
                    out.push_back("/fsanitize=address");
                }
                else
                {
                    warn_once("sanitizer '" + s + "' is not supported by msvc, ignored");
                }
            }
            return out;
        }
        return {"-fsanitize=" + join(f.sanitizers, ","), "-fno-omit-frame-pointer"};
    }

    std::vector<std::string> compile_flags(const Flags& f, bool pic, bool c = false) const
    {
        std::vector<std::string> out = msvc_like() ? msvc_compile_flags(f, c) : gcc_compile_flags(f, pic, c);
        append(out, sanitizers(f));
        append(out, f.compile_flags);
        return dedupe_flags(out);
    }

    // C sources are compiled as C, but by the same compiler driver as the C++ ones ("g++ -x c"
    // runs exactly what gcc runs): no second compiler to find that has to match it.
    std::vector<std::string> compile_command(const Flags& f, const std::string& src, const std::string& obj,
                                             const std::string& depfile, bool pic) const
    {
        const bool c = is_c_source(src);
        std::vector<std::string> cmd = base_command();
        append(cmd, compile_flags(f, pic, c));
        if (c)
        {
            std::erase_if(cmd, cxx_only_flag);
            append(cmd, msvc_like() ? std::vector<std::string>{"/TC"} : std::vector<std::string>{"-x", "c"});
        }
        if (msvc_like())
        {
            append(cmd, {"/showIncludes", "/c", src, "/Fo" + obj});
        }
        else
        {
            // -MD instead of -MMD: -MMD would also drop headers from -isystem directories
            append(cmd, {"-MD", "-MF", depfile, "-c", src, "-o", obj});
        }
        return cmd;
    }

    // `inputs` are object files followed by libraries built by us, in link order.
    std::vector<std::string> link_command(const Flags& f, Kind kind, const std::vector<std::string>& inputs,
                                          const std::string& out, bool needs_rpath) const
    {
        return msvc_like() ? msvc_link_command(f, kind, inputs, out)
                           : gcc_link_command(f, kind, inputs, out, needs_rpath);
    }

    std::vector<std::string> archive_command(const std::vector<std::string>& objs, const std::string& out) const
    {
        std::vector<std::string> cmd = {ar};
        append(cmd,
               msvc_like() ? std::vector<std::string>{"/nologo", "/OUT:" + out} : std::vector<std::string>{"rcs", out});
        append(cmd, objs);
        return cmd;
    }

  private:
    // The language standard, for C++ or C sources.
    void append_std_flag(std::vector<std::string>& out, const Flags& f, bool c) const
    {
        const std::optional<int>& std = c ? f.c_std : f.std;
        if (const std::string flag = !std ? "" : c ? c_std_flag(*std) : std_flag(*std); !flag.empty())
        {
            out.push_back(flag);
        }
    }

    std::vector<std::string> msvc_compile_flags(const Flags& f, bool c) const
    {
        std::vector<std::string> out = {"/nologo", "/EHsc"};
        append_std_flag(out, f, c);
        if (f.opt)
        {
            const char* flags[] = {"/Od", "/Od", "/O1", "/O2", "/O2", "/O1"}; // O0, Og, O1, O2, O3, Os
            out.push_back(flags[static_cast<int>(*f.opt)]);
        }
        if (f.debug_info.value_or(false))
        {
            out.push_back("/Z7");
        }
        if (f.warnings)
        {
            const char* flags[] = {"/W0", "/W3", "/W4"};
            out.push_back(flags[static_cast<int>(*f.warnings)]);
        }
        if (f.werror.value_or(false))
        {
            out.push_back("/WX");
        }
        if (f.lto.value_or(false))
        {
            out.push_back(family == Family::Msvc ? "/GL" : "-flto");
        }
        for (const auto& d : f.defines)
        {
            out.push_back("/D" + d);
        }
        for (const auto& i : f.include_dirs)
        {
            out.push_back("/I" + i);
        }
        for (const auto& i : f.system_include_dirs)
        {
            append(out, {"/external:I", i});
        }
        if (!f.system_include_dirs.empty())
        {
            out.push_back("/external:W0");
        }
        return out;
    }

    std::vector<std::string> gcc_compile_flags(const Flags& f, bool pic, bool c) const
    {
        std::vector<std::string> out;
        append_std_flag(out, f, c);
        if (f.opt)
        {
            out.push_back(gcc_opt_flag(*f.opt));
        }
        if (f.debug_info.value_or(false))
        {
            out.push_back("-g");
        }
        if (f.warnings == Warnings::Off)
        {
            out.push_back("-w");
        }
        else if (f.warnings == Warnings::On)
        {
            out.push_back("-Wall");
        }
        else if (f.warnings == Warnings::Extra)
        {
            append(out, {"-Wall", "-Wextra", "-Wpedantic"});
        }
        if (f.werror.value_or(false))
        {
            out.push_back("-Werror");
        }
        if (f.lto.value_or(false))
        {
            out.push_back("-flto");
        }
        if (pic && !target_windows)
        {
            out.push_back("-fPIC");
        }
        append_gcc_preprocessor_flags(out, f);
        return out;
    }

    std::vector<std::string> msvc_link_command(const Flags& f, Kind kind, const std::vector<std::string>& inputs,
                                               const std::string& out) const
    {
        const bool lto = f.lto.value_or(false);
        std::vector<std::string> cmd = base_command();
        cmd.push_back("/nologo");
        append(cmd, inputs);
        for (const auto& lib : f.libs)
        {
            cmd.push_back(lib + ".lib");
        }
        if (kind == Kind::SharedLib)
        {
            cmd.push_back("/LD");
        }
        append(cmd, sanitizers(f));
        if (lto && family == Family::ClangCl)
        {
            append(cmd, {"-flto", "-fuse-ld=lld"});
        }
        append(cmd, {"/Fe" + out, "/link"});
        if (f.debug_info.value_or(false))
        {
            cmd.push_back("/DEBUG");
        }
        if (lto && family == Family::Msvc)
        {
            cmd.push_back("/LTCG");
        }
        append(cmd, f.link_flags);
        return cmd;
    }

    std::vector<std::string> gcc_link_command(const Flags& f, Kind kind, const std::vector<std::string>& inputs,
                                              const std::string& out, bool needs_rpath) const
    {
        std::vector<std::string> cmd = base_command();
        append(cmd, inputs);
        if (kind == Kind::SharedLib)
        {
            cmd.push_back(target_apple ? "-dynamiclib" : "-shared");
            std::string file = fs::path(out).filename().string();
            if (target_apple)
            {
                cmd.push_back("-Wl,-install_name,@rpath/" + file);
            }
            else if (!target_windows)
            {
                cmd.push_back("-Wl,-soname," + file);
            }
        }
        if (needs_rpath && !target_windows)
        {
            cmd.push_back(target_apple ? "-Wl,-rpath,@loader_path" : "-Wl,-rpath,$ORIGIN");
        }
        if (f.lto.value_or(false))
        {
            cmd.push_back("-flto");
            if (f.opt)
            {
                cmd.push_back(gcc_opt_flag(*f.opt));
            }
        }
        append(cmd, sanitizers(f));
        // -fopenmp, -pthread, ... given as compile flags are needed when linking too
        for (const auto& flag : f.compile_flags)
        {
            if (compile_and_link_flag(flag))
            {
                cmd.push_back(flag);
            }
        }
        append(cmd, f.link_flags);
        for (const auto& lib : f.libs)
        {
            cmd.push_back("-l" + lib);
        }
        append(cmd, {"-o", out});
        return dedupe_flags(cmd);
    }
};

// Splits "[launcher...] compiler [flags...]" into the command part and trailing flags
// (tokens starting with '-'), so e.g. CXX="clang++ -stdlib=libc++" works.
inline void split_compiler_spec(const std::string& spec, std::vector<std::string>& cxx,
                                std::vector<std::string>& extra_flags)
{
    cxx.clear();
    extra_flags.clear();
    bool in_flags = false;
    for (const auto& tok : split(spec, ' '))
    {
        if (!in_flags && !cxx.empty() && tok.starts_with("-"))
        {
            in_flags = true;
        }
        (in_flags ? extra_flags : cxx).push_back(tok);
    }
}

// `spec` is the compiler command, optionally prefixed by a launcher ("ccache g++") and
// optionally followed by flags ("clang++ -stdlib=libc++"). The family is found by running
// `<compiler> --version` instead of guessing from the name, so g++-14,
// x86_64-w64-mingw32-g++, c++ or icpx all work.
inline std::optional<Toolchain> detect_toolchain(const std::string& spec, bool quiet = false)
{
    Toolchain tc;
    split_compiler_spec(spec, tc.cxx, tc.extra_flags);
    if (tc.cxx.empty())
    {
        if (!quiet)
        {
            console().error("no compiler given");
        }
        return std::nullopt;
    }
    std::string stem = str_lower(fs::path(tc.cxx.back()).stem().string());

    ProcessResult probe = run_capture({tc.cxx.back(), "--version"});
    if (!probe.started)
    {
        if (!quiet)
        {
            console().error("compiler '" + tc.cxx.back() + "' not found (" + probe.output + ")");
        }
        return std::nullopt;
    }
    std::string text = str_lower(probe.output);
    tc.version = probe.output.substr(0, probe.output.find_first_of("\r\n"));

    if (stem.find("clang-cl") != std::string::npos)
    {
        tc.family = Family::ClangCl;
    }
    else if (text.find("microsoft") != std::string::npos || stem == "cl")
    {
        tc.family = Family::Msvc;
    }
    else if (text.find("clang") != std::string::npos)
    {
        tc.family = Family::Clang;
    }
    else
    {
        tc.family = Family::Gcc;
        if (!quiet && text.find("free software foundation") == std::string::npos &&
            text.find("gcc") == std::string::npos && text.find("g++") == std::string::npos)
        {
            console().warning("unknown compiler '" + tc.cxx.back() + "', assuming a gcc compatible command line");
        }
    }

    if (std::string ar = env_var("AR"); !ar.empty())
    {
        tc.ar = ar;
    }
    else if (tc.family == Family::Msvc)
    {
        tc.ar = "lib";
    }
    else if (tc.family == Family::ClangCl)
    {
        tc.ar = "llvm-lib";
    }
    else
    {
        // cross compilers: x86_64-w64-mingw32-g++ -> x86_64-w64-mingw32-ar
        std::string name = fs::path(tc.cxx.back()).filename().string();
        size_t dash = name.rfind('-');
        bool triple = dash != std::string::npos && name.find('-') < dash &&
                      (name.ends_with("g++") || name.ends_with("gcc") || name.ends_with("c++"));
        tc.ar = triple ? name.substr(0, dash + 1) + "ar" : "ar";
    }
    return tc;
}

inline std::string default_compiler()
{
    if (std::string cxx = env_var("CXX"); !cxx.empty())
    {
        return cxx;
    }
#if defined(_MSC_VER) && defined(__clang__)
    return "clang-cl";
#elif defined(_MSC_VER)
    return "cl";
#else
    return "c++";
#endif
}

// ----------------------------------------------------------------------------------
// Targets
// ----------------------------------------------------------------------------------

// Extensions add_sources() picks up: C++, C and those of Build::add_language().
inline std::set<std::string>& source_extensions()
{
    static std::set<std::string> exts = {".cpp", ".cc", ".cxx", ".c++", ".c"};
    return exts;
}

inline bool is_source_file(const fs::path& p)
{
    return source_extensions().contains(p.extension().string());
}

// A compiler for other source files, e.g. GPU code:
//     b.add_language({.extensions = {".cu"}, .compiler = {"hipcc"}, .flags = {"--offload-arch=gfx1201"}});
// Files with these extensions are picked up by add_sources() and compiled with `compiler`
// (gcc style command line: -c, -o, and -MD -MF for automatic header tracking, which
// hipcc and nvcc support), then linked like any object with the C++ compiler. The
// target's -std, -O, -g, -D, -I and -isystem are passed along unless `inherit_flags`
// is false; warnings, sanitizers and raw compile_flags are not, other compilers often
// reject them. Runtime libraries go into the target's flags.libs / link_flags.
struct Language
{
    std::vector<std::string> extensions{};
    std::vector<std::string> compiler{};
    std::vector<std::string> flags{};
    bool inherit_flags = true;
};

class Fetched;

// A lazy path inside a fetched dependency (returned by Fetched::dir() and *fetched / "sub").
// Passing it to Target/Build methods defers fetching until a build actually needs it;
// converting it to std::filesystem::path resolves (and downloads if needed) on demand.
class FetchedPath
{
  public:
    FetchedPath(std::shared_ptr<Fetched> dep, fs::path sub = {}) : dep_(std::move(dep)), sub_(std::move(sub))
    {
    }

    FetchedPath operator/(const fs::path& sub) const
    {
        return FetchedPath(dep_, sub_.empty() ? sub : sub_ / sub);
    }

    const std::shared_ptr<Fetched>& fetched() const
    {
        return dep_;
    }
    const fs::path& subpath() const
    {
        return sub_;
    }

    fs::path resolve() const;
    operator fs::path() const;
    std::string string() const;
    std::string generic_string() const;

  private:
    std::shared_ptr<Fetched> dep_;
    fs::path sub_;
};

// A path given to a method of Build, Scope or Target: a plain path, or one inside a fetched
// dependency, which is only downloaded once a build needs the target.
struct PathArg
{
    fs::path plain;
    std::optional<FetchedPath> fetched;

    PathArg() = default;
    PathArg(const FetchedPath& p) : fetched(p)
    {
    }
    template <typename T>
        requires std::is_convertible_v<const T&, fs::path>
    PathArg(const T& p) : plain(p)
    {
    }

    bool empty() const
    {
        return !fetched && plain.empty();
    }
};

class Target
{
  public:
    Target(std::string name, Kind kind) : name_(std::move(name)), kind_(kind)
    {
    }

    // Applied when compiling and linking this target.
    Flags flags;
    // Also applied to every target that (transitively) links this one:
    // include directories, defines and system libraries a user of this target needs.
    Flags public_flags;
    // For imported targets: where they come from (shown by 'tree').
    std::string origin;
    // File name of the output instead of the platform default ("libfoo.so", "foo.exe").
    std::string output_name;
    // Relative paths given to this target (sources, include dirs, objects, copies) are
    // relative to this directory, see Build::scope(). Empty: the working directory.
    fs::path base;

    fs::path at(const fs::path& p) const
    {
        return base.empty() || p.is_absolute() ? p : (base / p).lexically_normal();
    }

    // An object file that becomes part of this target: archived into a static library,
    // linked into an executable / shared library, or, for a custom or header only target,
    // linked into everything that links it. If a command of any target produces it, the
    // archive / link waits for that command and reruns whenever it changes.
    Target& add_object(const fs::path& object)
    {
        objects_.push_back(display_path(at(object)));
        return *this;
    }

    const std::vector<std::string>& objects() const
    {
        return objects_;
    }

    struct Command
    {
        std::vector<std::string> args; // empty: copy inputs[0] to outputs[0]
        std::vector<std::string> inputs;
        std::vector<std::string> outputs;
        std::shared_ptr<Target> tool = nullptr; // runs this executable with `args`
    };

    struct SourceFilter
    {
        bool recursive = true;
        std::vector<std::string> exclude{}; // glob patterns matched against filename or relative path
    };

    // A path inside a fetched dependency, and what to do with it once it is downloaded.
    struct DeferredPath
    {
        enum class Kind
        {
            Sources,
            PublicInclude,
            Other
        };
        Kind kind; // shown by 'tree'
        FetchedPath path;
        std::function<void(const fs::path&)> use;
    };

    // A build step nobcpp knows nothing about (shader compilers, code generators...):
    // runs when an input changed, an output is missing or the command changed. It runs
    // before this target's sources are compiled (so it can generate headers), and
    // everything linking this target waits for it.
    Target& add_command(std::vector<std::string> args, const std::vector<fs::path>& inputs,
                        const std::vector<fs::path>& outputs)
    {
        Command c{std::move(args), {}, {}};
        for (const auto& i : inputs)
        {
            c.inputs.push_back(display_path(i));
        }
        for (const auto& o : outputs)
        {
            c.outputs.push_back(display_path(o));
        }
        commands_.push_back(std::move(c));
        return *this;
    }

    // Runs an executable of this build script, e.g. a code generator:
    //     gen->add_command(bin2inc, {"font.ttf", out}, {"font.ttf"}, {out});
    // It is built first, and the command runs again whenever the tool changed.
    Target& add_command(std::shared_ptr<Target> tool, std::vector<std::string> args,
                        const std::vector<fs::path>& inputs, const std::vector<fs::path>& outputs)
    {
        if (!tool || tool->kind() != Kind::Executable)
        {
            console().error("add_command() of '" + name_ + "': the tool must be an executable target");
            std::exit(1);
        }
        add_command(std::move(args), inputs, outputs);
        commands_.back().tool = tool;
        return contains(deps_, tool) ? *this : link(std::move(tool));
    }

    // Copies a file (e.g. a resource next to the executable), whenever it changed.
    // A directory copies every file below it.
    Target& add_copy(const PathArg& from_path, const fs::path& to)
    {
        return with_path(DeferredPath::Kind::Other, from_path, [this, to](const fs::path& from) {
            if (!fs::is_directory(from))
            {
                commands_.push_back({{}, {display_path(from)}, {display_path(to)}});
                return;
            }
            for (const auto& f : find_files_all(from))
            {
                commands_.push_back({{}, {display_path(f)}, {display_path(to / f.lexically_relative(from))}});
            }
        });
    }

    const std::vector<Command>& commands() const
    {
        return commands_;
    }

    // Adds all C++ and C sources below `dir` (sorted, so the link order is deterministic) and
    // makes `dir` a public include directory.
    Target& add_sources(const PathArg& dir_path, const SourceFilter& filter)
    {
        return with_path(DeferredPath::Kind::Sources, dir_path, [this, filter](const fs::path& dir) {
            auto wanted = [&](const fs::path& p) {
                return is_source_file(p) &&
                       std::none_of(filter.exclude.begin(), filter.exclude.end(), [&](const std::string& pattern) {
                           return glob_match(pattern, p.filename().generic_string()) ||
                                  glob_match(pattern, p.lexically_relative(dir).generic_string());
                       });
            };
            std::error_code ec;
            append(sources_, list_files(dir, filter.recursive, ec, wanted));
            if (ec)
            {
                console().error("cannot read source directory '" + dir.string() + "': " + ec.message());
            }
            add_include_dir(dir, true, false);
        });
    }

    Target& add_sources(const PathArg& dir_path, bool recursive = true)
    {
        return add_sources(dir_path, SourceFilter{.recursive = recursive});
    }

    Target& add_source(const PathArg& file)
    {
        return with_path(DeferredPath::Kind::Sources, file,
                         [this](const fs::path& p) { sources_.push_back(p.lexically_normal()); });
    }

    // Linking an executable only means that it is built first, for commands that run it.
    Target& link(std::shared_ptr<Target> dep)
    {
        deps_.push_back(std::move(dep));
        return *this;
    }

    // `system` include dirs are meant for third party headers: the compiler does not
    // report warnings inside them (-isystem / /external:I).
    Target& include_dir(const PathArg& dir, bool is_public = true, bool system = false)
    {
        return with_path(is_public ? DeferredPath::Kind::PublicInclude : DeferredPath::Kind::Other, dir,
                         [=, this](const fs::path& p) { add_include_dir(p, is_public, system); });
    }

    Target& system_include_dir(const PathArg& dir, bool is_public = true)
    {
        return include_dir(dir, is_public, true);
    }

    // an already resolved directory
    void add_include_dir(const fs::path& dir, bool is_public, bool system)
    {
        std::string d = display_path(dir);
        if (!d.empty() && d.back() == '/' && d.size() > 1)
        {
            d.pop_back();
        }
        Flags& f = is_public ? public_flags : flags;
        (system ? f.system_include_dirs : f.include_dirs).push_back(d);
    }

    Target& define(const std::string& define, bool is_public = false)
    {
        (is_public ? public_flags : flags).defines.push_back(define);
        return *this;
    }

    Target& link_lib(const std::string& lib)
    {
        public_flags.libs.push_back(lib);
        return *this;
    }

    const std::string& name() const
    {
        return name_;
    }

    Kind kind() const
    {
        return kind_;
    }

    const std::vector<fs::path>& sources() const
    {
        return sources_;
    }

    const std::vector<std::shared_ptr<Target>>& deps() const
    {
        return deps_;
    }

    // Paths in fetched dependencies that no build needed so far.
    const std::vector<DeferredPath>& deferred_paths() const
    {
        return deferred_paths_;
    }

    // Applies them, called once the dependencies are downloaded.
    void resolve_deferred_paths()
    {
        for (const auto& deferred : std::exchange(deferred_paths_, {}))
        {
            deferred.use(deferred.path.resolve());
        }
    }

  private:
    // Calls `use` with a plain path right away, with a fetched one once it is downloaded.
    Target& with_path(DeferredPath::Kind kind, const PathArg& path, std::function<void(const fs::path&)> use)
    {
        if (path.fetched)
        {
            deferred_paths_.push_back({kind, *path.fetched, std::move(use)});
        }
        else
        {
            use(at(path.plain));
        }
        return *this;
    }

    std::string name_;
    Kind kind_;
    std::vector<fs::path> sources_;
    std::vector<std::shared_ptr<Target>> deps_;
    std::vector<Command> commands_;
    std::vector<DeferredPath> deferred_paths_;
    std::vector<std::string> objects_;
};

// ----------------------------------------------------------------------------------
// Build cache: per output file the command hash, the time the command was started,
// the last duration, the peak memory and the discovered header dependencies.
// ----------------------------------------------------------------------------------

struct CacheEntry
{
    uint64_t hash = 0;
    int64_t stamp = 0; // file_time_type ticks when the job started
    double seconds = 0;
    uint64_t memory = 0; // peak in bytes, 0: unknown
    std::string display;
    std::string source; // compile jobs: the source file (its object goes when it is deleted)
    std::vector<std::string> deps;
    std::string diagnostics; // compiler output of the last successful run (warnings)

    // Runs again in the next build. Only its duration and memory are still useful.
    void mark_outdated()
    {
        hash = 0;
        diagnostics.clear();
    }
};

// Keeps multi-line text on a single cache line.
inline std::string escape_line(std::string_view s)
{
    constexpr std::string_view special = "\\\n\r\t";
    constexpr std::string_view letters = "\\nrt";
    std::string out;
    for (char c : s)
    {
        if (size_t i = special.find(c); i != std::string_view::npos)
        {
            out += '\\';
            c = letters[i];
        }
        out += c;
    }
    return out;
}

inline std::string unescape_line(std::string_view s)
{
    std::string out;
    for (size_t i = 0; i < s.size(); ++i)
    {
        char c = s[i];
        if (c == '\\' && i + 1 < s.size())
        {
            c = s[++i];
            c = c == 'n' ? '\n' : c == 'r' ? '\r' : c == 't' ? '\t' : c;
        }
        out += c;
    }
    return out;
}

inline bool has_text(std::string_view output)
{
    return strip_ansi(output).find_first_not_of(" \r\n\t") != std::string::npos;
}

// Wall clock time of a build, for `stats`.
struct BuildRecord
{
    double wall = 0;
    double cpu = 0; // sum of the durations of the jobs that ran
    int jobs_run = 0;
    int jobs_total = 0;
    int threads = 0;
};

class Cache
{
  public:
    std::unordered_map<std::string, CacheEntry> entries;
    std::optional<BuildRecord> last_build;
    std::optional<BuildRecord> last_full_build; // every job ran

    // One line per value, the first letter says what it is. Lines that follow an entry (E)
    // belong to it, malformed entries are skipped.
    void load(const fs::path& path)
    {
        std::ifstream in(path);
        std::string line;
        std::getline(in, line);
        strip_cr(line);
        if (line != header)
        {
            return;
        }
        CacheEntry* current = nullptr;
        while (std::getline(in, line))
        {
            strip_cr(line);
            if (line.size() < 2 || line[1] != '\t')
            {
                continue;
            }
            const char kind = line[0];
            const std::string value = line.substr(2);
            if (kind == 'E')
            {
                current = load_entry(value);
            }
            else if (kind == 'L' || kind == 'F')
            {
                BuildRecord r;
                std::istringstream ss(value);
                if (ss >> r.wall >> r.cpu >> r.jobs_run >> r.jobs_total >> r.threads)
                {
                    (kind == 'L' ? last_build : last_full_build) = r;
                }
            }
            else if (current && kind == 'D')
            {
                current->deps.push_back(value);
            }
            else if (current && kind == 'S')
            {
                current->source = value;
            }
            else if (current && kind == 'M')
            {
                current->memory = std::strtoull(value.c_str(), nullptr, 10);
            }
            else if (current && kind == 'O')
            {
                current->diagnostics = unescape_line(value);
            }
        }
    }

    void save(const fs::path& path) const
    {
        std::ostringstream out;
        out << header << "\n";
        for (const auto& [kind, r] : {std::pair{'L', &last_build}, std::pair{'F', &last_full_build}})
        {
            if (*r)
            {
                out << kind << "\t" << (*r)->wall << " " << (*r)->cpu << " " << (*r)->jobs_run << " "
                    << (*r)->jobs_total << " " << (*r)->threads << "\n";
            }
        }
        for (const auto& [output, e] : entries)
        {
            out << "E\t" << hex64(e.hash) << "\t" << e.stamp << "\t" << e.seconds << "\t" << output << "\t" << e.display
                << "\n";
            if (e.memory > 0)
            {
                out << "M\t" << e.memory << "\n";
            }
            if (!e.source.empty())
            {
                out << "S\t" << e.source << "\n";
            }
            for (const auto& d : e.deps)
            {
                out << "D\t" << d << "\n";
            }
            if (!e.diagnostics.empty())
            {
                out << "O\t" << escape_line(e.diagnostics) << "\n";
            }
        }
        write_file_atomic(path, out.str());
    }

  private:
    static constexpr const char* header = "nobcpp-cache 2";

    // "hash stamp seconds output display", separated by tabs. Null if it is malformed.
    CacheEntry* load_entry(const std::string& line)
    {
        std::istringstream ss(line);
        CacheEntry e;
        std::string output;
        ss >> std::hex >> e.hash >> std::dec >> e.stamp >> e.seconds;
        if (ss.get() != '\t' || !std::getline(ss, output, '\t') || !std::getline(ss, e.display, '\t'))
        {
            return nullptr;
        }
        return &(entries[output] = std::move(e));
    }
};

// ----------------------------------------------------------------------------------
// Jobs
// ----------------------------------------------------------------------------------

enum class JobType
{
    Compile,
    Link,
    Archive,
    Command // Target::add_command
};

enum class JobState
{
    UpToDate,
    Pending,
    Running,
    Done,
    Failed,
    Skipped
};

struct Job
{
    JobType type = JobType::Compile;
    std::string display; // source file for compiles, output file otherwise
    std::string output;
    std::string source;
    std::string depfile;
    std::vector<std::string> args; // hashed, written to compile_commands.json
    std::vector<std::string> inputs;
    std::vector<std::string> extra_outputs; // commands may write several files
    std::vector<int> deps;
    std::vector<int> dependents;

    bool dirty = false;
    bool has_history = false;
    bool foreign = false;  // compiled by a Language's compiler (no C++ color flags)
    double estimate = 1.0; // seconds, or relative weight if nothing was ever timed
    uint64_t source_bytes = 0;
    uint64_t memory = 0;   // expected peak in bytes, 0: never measured
    double priority = 0.0; // estimate + longest chain of dependents (critical path)

    JobState state = JobState::UpToDate;
    int pending_deps = 0;
    SteadyClock::time_point started;
    double seconds = 0;
    int64_t stamp = 0;
    ProcessResult result;
    std::string diagnostics; // output with /showIncludes lines removed
    std::vector<std::string> discovered_deps;
    int errors = 0;
    int warnings = 0;
};

// Parses a make style .d file as written by -MD.
inline std::vector<std::string> parse_depfile(const std::string& content)
{
    auto is_space = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
    // the target ends at the first ':' followed by whitespace (not "C:/...")
    size_t i = 0;
    while (i < content.size() && !(content[i] == ':' && (i + 1 == content.size() || is_space(content[i + 1]))))
    {
        ++i;
    }
    std::vector<std::string> deps;
    std::string current;
    auto finish_name = [&] {
        if (!current.empty())
        {
            deps.push_back(std::exchange(current, {}));
        }
    };
    for (++i; i < content.size(); ++i)
    {
        const char c = content[i];
        const char next = i + 1 < content.size() ? content[i + 1] : '\0';
        if (c == '\\' && (next == '\n' || next == '\r'))
        {
            // line continuation
            i += next == '\r' && i + 2 < content.size() && content[i + 2] == '\n' ? 2 : 1;
            finish_name();
        }
        else if ((c == '\\' && next == ' ') || (c == '$' && next == '$'))
        {
            current += next;
            ++i;
        }
        else if (c == '\n')
        {
            break; // -MP style phony targets follow, we don't need them
        }
        else if (is_space(c))
        {
            finish_name();
        }
        else
        {
            current += c;
        }
    }
    finish_name();
    return deps;
}

// Counts diagnostics in gcc/clang ("file:1:2: error:") and msvc
// ("file(1): error C1234:", "error LNK2019:") output.
inline void count_diagnostics(const std::string& output, int& errors, int& warnings)
{
    for (const std::string& line : split_lines(strip_ansi(output)))
    {
        auto has = [&](const char* text) { return line.find(text) != std::string::npos; };
        if (has(": error") || has(": fatal error") || has("error LNK"))
        {
            ++errors;
        }
        else if (has(": warning") || has("warning LNK"))
        {
            ++warnings;
        }
    }
}

// ----------------------------------------------------------------------------------
// JSON (just enough to read CMake's file API replies)
// ----------------------------------------------------------------------------------

struct Json
{
    enum class Type
    {
        Null,
        Bool,
        Number,
        String,
        Array,
        Object
    };
    Type type = Type::Null; // the values of Bool and Number are checked, but not stored
    std::string string;
    std::vector<Json> array;
    // object members; std::pair<std::string, Json> can't be used while Json is incomplete
    std::vector<std::string> keys;
    std::vector<Json> values;

    // Missing keys give a null value, so lookups can be chained.
    const Json& operator[](std::string_view key) const;

    static std::optional<Json> parse(std::string_view text)
    {
        Json value;
        return Parser{text}.parse_value(value, 0) ? std::optional(value) : std::nullopt;
    }

  private:
    // Every function reads one thing at `rest`, moves on, and returns false if it isn't there.
    struct Parser
    {
        std::string_view rest;

        // Skips spaces, then `c`.
        bool accept(char c)
        {
            while (!rest.empty() && std::isspace(static_cast<unsigned char>(rest[0])))
            {
                rest.remove_prefix(1);
            }
            if (rest.empty() || rest[0] != c)
            {
                return false;
            }
            rest.remove_prefix(1);
            return true;
        }

        // The four hex digits of a \u escape.
        bool parse_hex4(unsigned& out)
        {
            const char* end = rest.data() + 4;
            if (rest.size() < 4 || std::from_chars(rest.data(), end, out, 16).ptr != end)
            {
                return false;
            }
            rest.remove_prefix(4);
            return true;
        }

        // What follows "\u": a code point, or two halves of one (a surrogate pair).
        bool parse_unicode(std::string& out)
        {
            unsigned cp = 0;
            if (!parse_hex4(cp))
            {
                return false;
            }
            if (cp >= 0xd800 && cp <= 0xdbff && rest.starts_with("\\u"))
            {
                Parser ahead{rest.substr(2)};
                unsigned low = 0;
                if (ahead.parse_hex4(low) && low >= 0xdc00 && low <= 0xdfff)
                {
                    cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00);
                    rest = ahead.rest;
                }
            }
            append_utf8(out, cp);
            return true;
        }

        static void append_utf8(std::string& out, unsigned cp)
        {
            if (cp < 0x80)
            {
                out += static_cast<char>(cp);
                return;
            }
            // the first byte holds the length, the others 6 bits each
            const int more = cp < 0x800 ? 1 : cp < 0x10000 ? 2 : 3;
            const unsigned lead[] = {0, 0xc0, 0xe0, 0xf0};
            out += static_cast<char>(lead[more] | (cp >> (6 * more)));
            for (int i = more - 1; i >= 0; --i)
            {
                out += static_cast<char>(0x80 | ((cp >> (6 * i)) & 0x3f));
            }
        }

        bool parse_string(std::string& out)
        {
            if (!accept('"'))
            {
                return false;
            }
            while (!rest.empty())
            {
                const char c = rest[0];
                rest.remove_prefix(1);
                if (c == '"')
                {
                    return true;
                }
                if (c != '\\')
                {
                    out += c;
                    continue;
                }
                constexpr std::string_view letters = "\"\\/bfnrt";
                constexpr std::string_view meanings = "\"\\/\b\f\n\r\t";
                if (rest.starts_with('u'))
                {
                    rest.remove_prefix(1);
                    if (!parse_unicode(out))
                    {
                        return false;
                    }
                }
                else if (size_t i = rest.empty() ? letters.npos : letters.find(rest[0]); i != letters.npos)
                {
                    out += meanings[i];
                    rest.remove_prefix(1);
                }
                else
                {
                    return false;
                }
            }
            return false;
        }

        // The items of an object or array, after its opening bracket.
        bool parse_items(Json& v, int depth)
        {
            const bool is_object = v.type == Type::Object;
            const char end = is_object ? '}' : ']';
            if (accept(end))
            {
                return true;
            }
            do
            {
                if (is_object && (!parse_string(v.keys.emplace_back()) || !accept(':')))
                {
                    return false;
                }
                if (!parse_value((is_object ? v.values : v.array).emplace_back(), depth + 1))
                {
                    return false;
                }
            } while (accept(','));
            return accept(end);
        }

        bool parse_value(Json& v, int depth)
        {
            if (depth > 256)
            {
                return false;
            }
            for (auto [bracket, type] : {std::pair{'{', Type::Object}, std::pair{'[', Type::Array}})
            {
                if (accept(bracket))
                {
                    v.type = type;
                    return parse_items(v, depth);
                }
            }
            if (rest.starts_with('"'))
            {
                v.type = Type::String;
                return parse_string(v.string);
            }
            for (auto [word, type] :
                 {std::pair{"true", Type::Bool}, std::pair{"false", Type::Bool}, std::pair{"null", Type::Null}})
            {
                if (rest.starts_with(word))
                {
                    v.type = type;
                    rest.remove_prefix(std::strlen(word));
                    return true;
                }
            }
            const size_t length = std::min(rest.find_first_not_of("+-0123456789.eE"), rest.size());
            v.type = Type::Number;
            rest.remove_prefix(length);
            return length > 0;
        }
    };
};

inline const Json& Json::operator[](std::string_view key) const
{
    static const Json null;
    for (size_t i = 0; i < keys.size(); ++i)
    {
        if (keys[i] == key)
        {
            return values[i];
        }
    }
    return null;
}

// ----------------------------------------------------------------------------------
// Dependencies: fetching sources
// ----------------------------------------------------------------------------------

// Where to get a dependency from. Give either `git` (+ `ref` or `commit`) or `url`.
struct Source
{
    std::string git{};    // repository url (or local path)
    std::string ref{};    // tag or branch, resolved once and pinned in nobcpp.lock
    std::string commit{}; // exact commit, no lookup needed at all
    std::string url{};    // alternatively an archive: .tar.gz, .tar.xz, .zip
    bool submodules = false;
};

// Fetched files (in <build_dir>/_deps/src/<name>-<hash>[-sm]/...) are shown as
// "imgui/backends/imgui_impl_sdl3.cpp" instead of their full path.
inline std::string source_display_path(const fs::path& p)
{
    const std::string path = display_path(p);
    constexpr std::string_view marker = "/_deps/src/";
    const size_t pos = ("/" + path).find(marker); // also at the start of the path
    if (pos == std::string::npos)
    {
        return path;
    }
    const std::string rest = path.substr(pos + marker.size() - 1);
    const size_t slash = std::min(rest.find('/'), rest.size());
    const std::string dir = rest.substr(0, slash);
    size_t dash = dir.rfind('-');
    if (dash != std::string::npos && dir.ends_with("-sm"))
    {
        dash = dir.rfind('-', dash - 1);
    }
    return dash == std::string::npos ? path : dir.substr(0, dash) + rest.substr(slash);
}

inline std::string unique_suffix()
{
    return std::to_string(SteadyClock::now().time_since_epoch().count());
}

inline bool is_full_commit(const std::string& s)
{
    return s.size() == 40 &&
           std::all_of(s.begin(), s.end(), [](char c) { return std::isxdigit(static_cast<unsigned char>(c)); });
}

// Moves a finished download into the cache. Another nobcpp process may have been
// faster, then its copy is used.
inline bool publish_dir(const fs::path& tmp, const fs::path& dest)
{
    std::error_code ec;
    fs::rename(tmp, dest, ec);
    if (ec)
    {
        fs::remove_all(tmp, ec);
        return fs::exists(dest);
    }
    return true;
}

// nobcpp.lock pins tags and branches to the commit they pointed to when first used.
class Lockfile
{
  public:
    struct Entry
    {
        std::string url;
        std::string ref;
        std::string commit;
    };
    std::map<std::string, Entry> entries;

    explicit Lockfile(fs::path path) : path_(std::move(path))
    {
        for (const std::string& line : split_lines(read_file(path_).value_or("")))
        {
            if (line.empty() || line[0] == '#')
            {
                continue;
            }
            std::istringstream ss(line);
            std::string name;
            Entry e;
            if (std::getline(ss, name, '\t') && std::getline(ss, e.url, '\t') && std::getline(ss, e.ref, '\t') &&
                std::getline(ss, e.commit, '\t'))
            {
                entries[name] = e;
            }
        }
    }

    void save() const
    {
        std::string text = "# nobcpp.lock: the exact commits of fetched dependencies, commit this file.\n"
                           "# './nobcpp update' moves tags and branches to their current commit.\n";
        for (const auto& [name, e] : entries)
        {
            text += name + "\t" + e.url + "\t" + e.ref + "\t" + e.commit + "\n";
        }
        write_file_atomic(path_, text);
    }

  private:
    fs::path path_;
};

inline std::string tail_lines(const std::string& text, int count)
{
    size_t pos = text.size();
    if (pos > 0 && text[pos - 1] == '\n')
    {
        --pos;
    }
    while (count-- > 0)
    {
        size_t nl = pos == 0 ? std::string::npos : text.rfind('\n', pos - 1);
        if (nl == std::string::npos)
        {
            return text;
        }
        pos = nl;
    }
    return text.substr(pos + 1);
}

// Runs a command and returns its output, or nothing after a readable error if it fails.
inline std::optional<std::string> run_or_explain(const std::vector<std::string>& cmd, const std::string& what)
{
    ProcessResult r = run_capture(cmd);
    if (r.exit_code != 0)
    {
        console().error(what + " failed:\n" + console().dim("$ " + join(cmd, " ")) + "\n" + tail_lines(r.output, 30));
        return std::nullopt;
    }
    return r.output;
}

struct ResolvedGitRef
{
    std::string commit;
    std::string ref; // branch name when resolving HEAD via --symref, else the requested ref
};

// Resolves a tag, branch or HEAD to a commit with `git ls-remote`. For HEAD, --symref
// also yields the remote's default branch name so nobcpp.lock is easier to read.
inline std::optional<ResolvedGitRef> resolve_git_ref(const std::string& url, const std::string& ref)
{
    if (is_full_commit(ref))
    {
        return ResolvedGitRef{ref, ref};
    }
    std::vector<std::string> cmd = {"git", "ls-remote"};
    if (ref == "HEAD")
    {
        append(cmd, {"--symref", url, "HEAD"});
    }
    else
    {
        append(cmd, {url, ref, ref + "^{}"});
    }
    auto output = run_or_explain(cmd, "looking up '" + ref + "' in " + url);
    if (!output)
    {
        return std::nullopt;
    }
    // annotated tags: the peeled entry (^{}) is the commit, the plain one the tag object
    std::map<std::string, std::string> found;
    std::string default_branch;
    for (const std::string& line : split_lines(*output))
    {
        const size_t tab = line.find('\t');
        if (tab == std::string::npos)
        {
            continue;
        }
        const std::string left = line.substr(0, tab);
        const std::string right = line.substr(tab + 1);
        if (left.starts_with("ref: ") && right == "HEAD")
        {
            constexpr std::string_view branches = "ref: refs/heads/";
            default_branch = left.substr(left.starts_with(branches) ? branches.size() : 5);
            continue;
        }
        found[right] = left;
    }
    for (const std::string& name : {"refs/tags/" + ref + "^{}", "refs/tags/" + ref, "refs/heads/" + ref, ref})
    {
        if (auto it = found.find(name); it != found.end())
        {
            return ResolvedGitRef{it->second, ref == "HEAD" && !default_branch.empty() ? default_branch : ref};
        }
    }
    console().error("'" + ref + "' is neither a tag nor a branch of " + url);
    return std::nullopt;
}

inline bool fetch_git(const std::string& url, const std::string& commit, bool submodules, const fs::path& dest)
{
    std::error_code ec;
    fs::create_directories(dest.parent_path(), ec);
    fs::path tmp = dest.string() + ".tmp-" + unique_suffix();
    const std::string t = tmp.string();
    auto git = [&](const std::vector<std::string>& args) {
        std::vector<std::string> cmd = {"git", "-C", t, "-c", "advice.detachedHead=false"};
        append(cmd, args);
        return cmd;
    };
    auto succeeds = [](const std::vector<std::string>& cmd) { return run_capture(cmd).exit_code == 0; };

    bool ok = false;
    // a shallow fetch of exactly the commit is fast, but not every server allows it
    if (succeeds({"git", "init", "-q", t}) && succeeds(git({"fetch", "-q", "--depth", "1", url, commit})))
    {
        ok = succeeds(git({"checkout", "-q", "--detach", "FETCH_HEAD"}));
    }
    else
    {
        fs::remove_all(tmp, ec);
        ok = run_or_explain({"git", "clone", "-q", url, t}, "cloning " + url) &&
             run_or_explain(git({"checkout", "-q", "--detach", commit}), "checking out " + commit);
    }
    if (ok && submodules)
    {
        ok = run_or_explain({"git", "-C", t, "submodule", "update", "-q", "--init", "--recursive", "--depth", "1"},
                            "fetching submodules of " + url)
                 .has_value();
    }
    if (!ok)
    {
        fs::remove_all(tmp, ec);
        return false;
    }
    return publish_dir(tmp, dest);
}

inline bool fetch_archive(const std::string& url, const fs::path& dest)
{
    std::error_code ec;
    const fs::path tmp = dest.string() + ".tmp-" + unique_suffix();
    fs::path root = tmp / "x";
    fs::create_directories(root, ec);
    const std::string file = (tmp / fs::path(url.substr(0, url.find_first_of("?#"))).filename()).string();
    bool ok = run_or_explain({"curl", "-fsSL", "-o", file, url}, "downloading " + url).has_value();
    if (ok)
    {
        // bsdtar (Windows, macOS) also unpacks zips, GNU tar needs unzip for them
        ok =
            run_capture({"tar", "-xf", file, "-C", root.string()}).exit_code == 0 ||
            (file.ends_with(".zip") && run_or_explain({"unzip", "-q", file, "-d", root.string()}, "unpacking " + file));
        if (!ok)
        {
            console().error("could not unpack " + file);
        }
    }
    if (ok)
    {
        // most archives contain a single top level directory, use that as the root
        std::vector<fs::path> entries;
        for (const auto& e : fs::directory_iterator(root, ec))
        {
            entries.push_back(e.path());
        }
        if (entries.size() == 1 && fs::is_directory(entries[0]))
        {
            root = entries[0];
        }
        ok = publish_dir(root, dest);
    }
    fs::remove_all(tmp, ec);
    return ok;
}

// A fetched source tree, see Build::fetch. Resolution and download happen lazily when
// a build actually needs the dependency (or when dir()/version() is converted to a path).
class Fetched : public std::enable_shared_from_this<Fetched>
{
  public:
    Fetched(std::string name, Source source, std::function<void(Fetched&)> resolver)
        : name_(std::move(name)), source_(std::move(source)), resolver_(std::move(resolver))
    {
    }

    const std::string& name() const
    {
        return name_;
    }
    const Source& source() const
    {
        return source_;
    }
    bool resolved() const
    {
        return !version_.empty();
    }

    // commit (or a hash of the archive url)
    const std::string& version()
    {
        ensure_resolved();
        return version_;
    }

    // Lazy path to the fetched directory; Target/Build methods defer fetching until needed.
    FetchedPath dir()
    {
        return FetchedPath(shared_from_this());
    }

    FetchedPath operator/(const fs::path& sub)
    {
        return FetchedPath(shared_from_this(), sub);
    }

    const fs::path& resolved_dir()
    {
        ensure_resolved();
        return dir_;
    }

    void set_resolved(std::string version, fs::path dir)
    {
        version_ = std::move(version);
        dir_ = std::move(dir);
    }

    void ensure_resolved()
    {
        if (!resolved())
        {
            resolver_(*this);
        }
    }

  private:
    std::string name_;
    Source source_;
    std::function<void(Fetched&)> resolver_;
    std::string version_; // empty: not resolved yet
    fs::path dir_;
};

inline fs::path FetchedPath::resolve() const
{
    const fs::path& base = dep_->resolved_dir();
    return sub_.empty() ? base : base / sub_;
}

inline FetchedPath::operator fs::path() const
{
    return resolve();
}

inline std::string FetchedPath::string() const
{
    return resolve().string();
}

inline std::string FetchedPath::generic_string() const
{
    return resolve().generic_string();
}

// How to build a fetched CMake project and what to use from it, see Build::cmake.
struct CMakeOptions
{
    std::vector<std::string> targets{};             // CMake targets to link: "SDL3::SDL3-static"
    std::vector<std::string> options{};             // configure options: "SDL_SHARED=OFF"
    std::string package{};                          // find_package name, default: namespace of targets[0]
    std::vector<std::string> components{};          // find_package(... COMPONENTS ...)
    std::vector<std::string> probe_variables{};     // set before find_package: "SFML_STATIC_LIBRARIES=TRUE"
    std::string build_type{};                       // default: Debug/Release/... from the active profiles
    std::string source_subdir{};                    // if CMakeLists.txt is not at the root
    std::vector<std::shared_ptr<Target>> depends{}; // other cmake dependencies it needs
};

// How to build another nobcpp project (fetched or local) and import its targets, see
// Build::nobcpp. Always builds out-of-source inside build/_deps.
struct NobCppOptions
{
    std::vector<std::string> targets{};  // targets to export (optional if project has a single library)
    std::vector<std::string> options{};  // extra CLI arguments for the dependency's build script
    std::vector<std::string> profiles{}; // override profiles (default: active built-in profiles)
    std::string name{};                  // target name in this project (default: dep or directory name)
    std::string source_subdir{};         // if nobcpp.cpp is not at the root
    std::string script = "nobcpp.cpp";   // build script file name
};

// The C compiler that belongs to a C++ compiler: g++-14 -> gcc-14, clang++ -> clang.
inline std::string c_compiler_for(const std::string& cxx)
{
    if (std::string cc = env_var("CC"); !cc.empty())
    {
        return cc;
    }
    fs::path p(cxx);
    std::string name = p.filename().string();
    for (auto [from, to] :
         {std::pair{"clang++", "clang"}, std::pair{"g++", "gcc"}, std::pair{"c++", "cc"}, std::pair{"icpx", "icx"}})
    {
        size_t pos = name.rfind(from);
        if (pos != std::string::npos)
        {
            name.replace(pos, std::strlen(from), to);
            return p.has_parent_path() ? (p.parent_path() / name).string() : name;
        }
    }
    return cxx; // cl and clang-cl compile C as well
}

// Splits a command line fragment ("-I/a -DX", "path\ with\ space") into arguments.
inline std::vector<std::string> split_args(const std::string& s)
{
    std::vector<std::string> out;
    std::string cur;
    bool in_token = false;
    char quote = 0;
    for (size_t i = 0; i < s.size(); ++i)
    {
        char c = s[i];
        if (quote)
        {
            if (c == quote)
            {
                quote = 0;
            }
            else
            {
                cur += c;
            }
        }
        else if (c == '"' || c == '\'')
        {
            quote = c;
            in_token = true;
        }
        else if (c == '\\' && i + 1 < s.size() && s[i + 1] == ' ')
        {
            cur += ' ';
            ++i;
            in_token = true;
        }
        else if (std::isspace(static_cast<unsigned char>(c)))
        {
            if (in_token)
            {
                out.push_back(cur);
            }
            cur.clear();
            in_token = false;
        }
        else
        {
            cur += c;
            in_token = true;
        }
    }
    if (in_token)
    {
        out.push_back(cur);
    }
    return out;
}

// Compile and link flags a CMake target hands to its users, as reported by CMake.
struct ImportedFlags
{
    std::vector<std::string> includes;
    std::vector<std::string> defines;
    std::vector<std::string> compile;
    std::vector<std::string> link;

    // The text file has one flag per line: its kind, a tab and the flag.
    std::vector<std::pair<char, std::vector<std::string>*>> lists()
    {
        return {{'I', &includes}, {'D', &defines}, {'C', &compile}, {'L', &link}};
    }

    void save(const fs::path& path)
    {
        std::string text;
        for (const auto& [kind, values] : lists())
        {
            for (const auto& v : *values)
            {
                text += kind + ("\t" + v) + "\n";
            }
        }
        write_file_atomic(path, text);
    }

    static std::optional<ImportedFlags> load(const fs::path& path)
    {
        auto text = read_file(path);
        if (!text)
        {
            return std::nullopt;
        }
        ImportedFlags f;
        for (const std::string& line : split_lines(*text))
        {
            for (const auto& [kind, values] : f.lists())
            {
                if (line.size() >= 2 && line[0] == kind)
                {
                    values->push_back(line.substr(2));
                }
            }
        }
        return f;
    }

    // Reads the reply of CMake's file API for the probe executable.
    static std::optional<ImportedFlags> from_file_api(const fs::path& build_dir, std::string& error)
    {
        fs::path reply = build_dir / ".cmake" / "api" / "v1" / "reply";
        std::error_code ec;
        const std::vector<fs::path> indexes =
            list_files(reply, false, ec, [](const fs::path& p) { return p.filename().string().starts_with("index-"); });
        if (indexes.empty())
        {
            error = "CMake wrote no file API reply (CMake 3.14 or newer is needed)";
            return std::nullopt;
        }
        auto load = [&](const fs::path& p) {
            auto text = read_file(p);
            return text ? Json::parse(*text) : std::nullopt;
        };
        auto index = load(indexes.back());
        if (!index)
        {
            error = "unreadable CMake file API index";
            return std::nullopt;
        }
        auto model = load(reply / (*index)["reply"]["codemodel-v2"]["jsonFile"].string);
        if (!model || (*model)["configurations"].array.empty())
        {
            error = "unreadable CMake codemodel";
            return std::nullopt;
        }
        std::string target_file;
        for (const auto& t : (*model)["configurations"].array[0]["targets"].array)
        {
            if (t["name"].string == "nobcpp_probe")
            {
                target_file = t["jsonFile"].string;
            }
        }
        auto target = load(reply / target_file);
        if (target_file.empty() || !target)
        {
            error = "the probe target is missing from the CMake codemodel";
            return std::nullopt;
        }

        ImportedFlags f;
        for (const auto& group : (*target)["compileGroups"].array)
        {
            if (group["language"].string != "CXX")
            {
                continue;
            }
            for (const auto& inc : group["includes"].array)
            {
                f.includes.push_back(inc["path"].string);
            }
            for (const auto& def : group["defines"].array)
            {
                f.defines.push_back(def["define"].string);
            }
            for (const auto& frag : group["compileCommandFragments"].array)
            {
                for (const auto& a : split_args(frag["fragment"].string))
                {
                    // the language standard is ours to choose
                    if (!a.starts_with("-std=") && !a.starts_with("/std:") && !a.starts_with("-std:"))
                    {
                        f.compile.push_back(a);
                    }
                }
            }
        }
        for (const auto& frag : (*target)["link"]["commandFragments"].array)
        {
            append(f.link, split_args(frag["fragment"].string));
        }
        return f;
    }
};

// The link line of the CMake probe also has flags of the probe itself: it is a console
// program (/SUBSYSTEM), built with some MSVC runtime (/MD, a compile flag that lld-link
// rejects). Neither says anything about the imported libraries.
inline bool probe_link_flag(const std::string& flag)
{
    const std::string low = str_lower(flag);
    static const std::set<std::string> runtimes = {"mt", "mtd", "md", "mdd"};
    return low.size() > 1 && (low[0] == '/' || low[0] == '-') &&
           (low.substr(1).starts_with("subsystem:") || runtimes.contains(low.substr(1)));
}

// Compile time as a function of the source size: t = a * bytes^k, fitted in log space.
// Measured on real projects k is small (~0.2): includes dominate, a file 10x larger
// takes far less than 10x as long, so a linear "seconds per byte" is badly wrong.
struct SizeModel
{
    double a = 0;
    double k = 0;

    bool valid() const
    {
        return a > 0;
    }

    double predict(double bytes) const
    {
        return a * std::pow(std::max(bytes, 1.0), k);
    }

    // samples: (bytes, seconds)
    static SizeModel fit(const std::vector<std::pair<double, double>>& samples)
    {
        SizeModel m;
        if (samples.empty())
        {
            return m;
        }
        double mx = 0, my = 0;
        for (const auto& [b, t] : samples)
        {
            mx += std::log(std::max(b, 1.0));
            my += std::log(std::max(t, 1e-3));
        }
        mx /= samples.size();
        my /= samples.size();
        double cov = 0, var = 0;
        for (const auto& [b, t] : samples)
        {
            double dx = std::log(std::max(b, 1.0)) - mx;
            cov += dx * (std::log(std::max(t, 1e-3)) - my);
            var += dx * dx;
        }
        // few or similar sized samples: no trend, the (geometric) mean time per file
        m.k = samples.size() >= 5 && var > 1e-6 ? std::clamp(cov / var, 0.0, 1.0) : 0.0;
        m.a = std::exp(my - m.k * mx);
        return m;
    }
};

// ----------------------------------------------------------------------------------
// Command line
// ----------------------------------------------------------------------------------

// nobcpp's commands, for parsing and 'help'.
inline const std::vector<std::pair<std::string, std::string>>& command_help()
{
    static const std::vector<std::pair<std::string, std::string>> cmds = {
        {"build", "build all targets (default), or named ones: build [targets...]"},
        {"rebuild", "clean and build (all targets, or named ones): rebuild [targets...]"},
        {"run", "build, then run an executable: run [target] [-- args...]"},
        {"clean", "remove the active profile's build directory"},
        {"cleanall", "remove the whole build directory, including the timing history"},
        {"compdb", "write compile_commands.json without building"},
        {"stats", "show how long each translation unit took to compile and how much memory it needed"},
        {"warnings", "replay stored warnings of all files: warnings [path filter...]"},
        {"tree", "show targets, sources and dependencies"},
        {"update", "move tags/branches of fetched dependencies to their latest commit: update [names...]"},
        {"export", "build targets and write their public flags to a file: export <file> [targets...]"},
        {"help", "show this help"},
    };
    return cmds;
}

inline bool is_command(const std::string& s)
{
    const auto& cmds = command_help();
    return std::any_of(cmds.begin(), cmds.end(), [&](const auto& cmd) { return cmd.first == s; });
}

struct Options
{
    std::vector<std::string> positionals; // commands, profiles, targets
    std::vector<std::string> profiles;    // from -p
    std::vector<std::string> run_args;    // after --
    int jobs = 0;
    std::optional<uint64_t> max_ram; // bytes, 0: no limit
    bool verbose = false;
    bool fail_fast = false;
    bool offline = false;
    ColorMode color = ColorMode::Auto;
    std::string cxx;
    std::string build_dir;

    // --name[=value] options nobcpp doesn't know: the build script's own (Build::option),
    // an error if none claims them
    struct Custom
    {
        std::string name;                 // without "--"
        std::optional<std::string> value; // --name=value
        int next_positional = -1;         // index in positionals of the argument after it
        bool claimed = false;
    };
    std::vector<Custom> custom;
};

// An option of the build script, as listed by 'help'.
struct ScriptOption
{
    std::string name;
    std::string value; // default, "" for flags
    std::string help;
    bool is_flag;
};

// The parsed command line: nobcpp's options and the positional arguments (commands,
// profiles, targets). Options it doesn't know are kept until the build script claims
// them with option() / flag(); check_unclaimed() reports the rest.
class CommandLine
{
  public:
    CommandLine(int argc, char** argv)
    {
        // hints print the command the way it was typed ("./nobcpp"), unless that was a
        // long absolute path
        program_ = argc > 0 ? argv[0] : "nobcpp";
        if (fs::path(program_).is_absolute())
        {
            program_ = fs::path(program_).filename().string();
        }
        parse(std::vector<std::string>(argv + std::min(argc, 1), argv + argc));
    }

    const Options& options() const
    {
        return options_;
    }

    const std::string& program() const
    {
        return program_;
    }

    const std::vector<ScriptOption>& script_options() const
    {
        return script_options_;
    }

    const std::vector<std::string>& dir_tags() const
    {
        return dir_tags_;
    }

    [[noreturn]] void usage_error(const std::string& message) const
    {
        console().error(message);
        console().println("run '" + program_ + " help' for usage");
        std::exit(2);
    }

    std::string option(const std::string& name, const std::string& default_value, const std::string& help,
                       bool affects_build_dir = false)
    {
        check_option_name(name);
        script_options_.push_back({name, default_value, help, false});
        std::string value = default_value;
        for (auto& opt : options_.custom)
        {
            if (opt.name != name)
            {
                continue;
            }
            opt.claimed = true;
            if (opt.value)
            {
                value = *opt.value;
            }
            else if (opt.next_positional >= 0 && opt.next_positional < static_cast<int>(options_.positionals.size()))
            {
                value = options_.positionals[opt.next_positional];
                options_.positionals[opt.next_positional].clear(); // not a command or profile
            }
            else
            {
                usage_error("missing value for --" + name);
            }
        }
        if (affects_build_dir && value != default_value)
        {
            add_dir_tag(name + "_" + value);
        }
        return value;
    }

    bool flag(const std::string& name, bool default_value, const std::string& help, bool affects_build_dir = false)
    {
        check_option_name(name);
        script_options_.push_back({name, "", help, true});
        bool value = default_value;
        for (auto& opt : options_.custom)
        {
            bool negated = opt.name == "no-" + name;
            if (opt.name != name && !negated)
            {
                continue;
            }
            opt.claimed = true;
            if (opt.value)
            {
                std::string v = str_lower(*opt.value);
                if (v != "true" && v != "false" && v != "1" && v != "0" && v != "on" && v != "off")
                {
                    usage_error("--" + opt.name + " expects true or false, not '" + *opt.value + "'");
                }
                value = v == "true" || v == "1" || v == "on";
            }
            else
            {
                value = true;
            }
            if (negated)
            {
                value = !value;
            }
        }
        if (affects_build_dir && value != default_value)
        {
            add_dir_tag(value ? name : "no-" + name);
        }
        return value;
    }

    // Before the positional arguments are interpreted: a typo in an option makes its
    // value look like an unknown command.
    void check_unclaimed() const
    {
        for (const auto& opt : options_.custom)
        {
            if (!opt.claimed)
            {
                usage_error("unknown option '--" + opt.name + "'" +
                            (script_options_.empty() ? "" : " (the build script's options are listed by help)"));
            }
        }
    }

  private:
    std::string program_;
    Options options_;
    std::vector<ScriptOption> script_options_;
    std::vector<std::string> dir_tags_;

    void add_dir_tag(const std::string& value)
    {
        const std::string tag = file_name_from(value);
        if (!tag.empty() && !contains(dir_tags_, tag))
        {
            dir_tags_.push_back(tag);
        }
    }

    static void check_option_name(const std::string& name)
    {
        static const std::set<std::string> builtin = {"help",     "verbose", "fail-fast", "offline",
                                                      "no-color", "color",   "max-ram",   "jobs",
                                                      "profile",  "cxx",     "cc",        "build-dir"};
        if (builtin.contains(name))
        {
            console().error("option '--" + name + "' is reserved by nobcpp");
            std::exit(1);
        }
    }

    int parse_jobs(const std::string& text) const
    {
        int jobs = 0;
        const char* end = text.data() + text.size();
        auto [parsed_to, error] = std::from_chars(text.data(), end, jobs);
        if (error != std::errc() || parsed_to != end)
        {
            usage_error("invalid job count '" + text + "'");
        }
        return jobs;
    }

    uint64_t parse_max_ram(const std::string& text) const
    {
        const auto bytes = text == "off" ? 0 : parse_memory(text);
        if (!bytes)
        {
            usage_error("invalid memory size '" + text + "', use e.g. 8G, 1500M or off");
        }
        return *bytes;
    }

    ColorMode parse_color(const std::string& text) const
    {
        for (auto [name, mode] : {std::pair{"auto", ColorMode::Auto}, std::pair{"always", ColorMode::Always},
                                  std::pair{"never", ColorMode::Never}})
        {
            if (text == name)
            {
                return mode;
            }
        }
        usage_error("--color must be auto, always or never");
    }

    void parse(const std::vector<std::string>& args)
    {
        size_t i = 0;
        std::string value; // of the option `takes_value` just matched
        // Whether args[i] is the option `name` with a value: "--name value" or "--name=value".
        auto takes_value = [&](const std::string& name) {
            if (args[i].starts_with(name + "="))
            {
                value = args[i].substr(name.size() + 1);
                return true;
            }
            if (args[i] != name)
            {
                return false;
            }
            if (i + 1 >= args.size())
            {
                usage_error("missing value for " + name);
            }
            value = args[++i];
            return true;
        };
        for (; i < args.size(); ++i)
        {
            const std::string arg = args[i];
            if (arg == "--")
            {
                options_.run_args.assign(args.begin() + i + 1, args.end());
                break;
            }
            else if (arg == "-h" || arg == "--help")
            {
                options_.positionals.push_back("help");
            }
            else if (arg == "-v" || arg == "--verbose")
            {
                options_.verbose = true;
            }
            else if (arg == "--fail-fast")
            {
                options_.fail_fast = true;
            }
            else if (arg == "--offline")
            {
                options_.offline = true;
            }
            else if (arg == "--no-color")
            {
                options_.color = ColorMode::Never;
            }
            else if (takes_value("--color"))
            {
                options_.color = parse_color(value);
            }
            else if (takes_value("--jobs") || takes_value("-j"))
            {
                options_.jobs = parse_jobs(value);
            }
            else if (arg.size() > 2 && arg.starts_with("-j") && std::isdigit(static_cast<unsigned char>(arg[2])))
            {
                options_.jobs = parse_jobs(arg.substr(2)); // -j8
            }
            else if (takes_value("--max-ram"))
            {
                options_.max_ram = parse_max_ram(value);
            }
            else if (takes_value("--profile") || takes_value("-p"))
            {
                append(options_.profiles, split(value, ','));
            }
            else if (takes_value("--cxx") || takes_value("--cc"))
            {
                options_.cxx = value;
            }
            else if (takes_value("--build-dir"))
            {
                options_.build_dir = value;
            }
            else if (arg.size() > 2 && arg.starts_with("--"))
            {
                // maybe an option of the build script, checked once it registered them
                Options::Custom opt;
                const size_t eq = arg.find('=');
                opt.name = arg.substr(2, eq == std::string::npos ? eq : eq - 2);
                if (eq != std::string::npos)
                {
                    opt.value = arg.substr(eq + 1);
                }
                else if (i + 1 < args.size() && !args[i + 1].starts_with('-'))
                {
                    opt.next_positional = static_cast<int>(options_.positionals.size());
                }
                options_.custom.push_back(opt);
            }
            else if (arg.size() > 1 && arg[0] == '-')
            {
                usage_error("unknown option '" + arg + "'");
            }
            else
            {
                options_.positionals.push_back(arg);
            }
        }
    }
};

// ----------------------------------------------------------------------------------
// Profiles, targets, languages and where outputs go
// ----------------------------------------------------------------------------------

// Named sets of flags. Several can be active at once and are merged in order.
class Profiles
{
  public:
    Profiles()
    {
        set("debug", {.opt = Opt::O0, .debug_info = true});
        set("release", {.opt = Opt::O3, .debug_info = false, .defines = {"NDEBUG"}});
        set("relwithdebinfo", {.opt = Opt::O2, .debug_info = true, .defines = {"NDEBUG"}});
        set("asan", {.debug_info = true, .sanitizers = {"address", "undefined"}});
        set("tsan", {.debug_info = true, .sanitizers = {"thread"}});
    }

    void set(const std::string& name, const Profile& p)
    {
        if (!profiles_.contains(name))
        {
            order_.push_back(name);
        }
        profiles_[name] = p;
    }

    bool contains(const std::string& name) const
    {
        return profiles_.contains(name);
    }

    const std::vector<std::string>& names() const
    {
        return order_;
    }

    // The profiles selected on the command line (-p and profile names among the
    // positional arguments), in order and without repetitions, or `fallback`.
    std::vector<std::string> selected(const Options& o, const std::string& fallback) const
    {
        std::vector<std::string> out;
        auto add = [&](const std::string& name) {
            if (!nob::contains(out, name))
            {
                out.push_back(name);
            }
        };
        std::for_each(o.profiles.begin(), o.profiles.end(), add);
        for (const auto& p : o.positionals)
        {
            if (!is_command(p) && contains(p))
            {
                add(p);
            }
        }
        if (out.empty())
        {
            out.push_back(fallback);
        }
        return out;
    }

    Flags merged(const std::vector<std::string>& names) const
    {
        Flags f;
        for (const auto& name : names)
        {
            f.merge(profiles_.at(name));
        }
        return f;
    }

  private:
    std::map<std::string, Profile> profiles_;
    std::vector<std::string> order_;
};

// All targets of the build script.
class Targets
{
  public:
    // A library and an executable may share a name (libastra.a and astra), names only
    // have to be unique per kind of target.
    std::shared_ptr<Target> add(const std::string& name, Kind kind)
    {
        for (const auto& t : all_)
        {
            if (t->name() == name && t->kind() == kind)
            {
                console().error("duplicate target name '" + name + "'");
                std::exit(1);
            }
        }
        auto target = std::make_shared<Target>(name, kind);
        all_.push_back(target);
        return target;
    }

    const std::vector<std::shared_ptr<Target>>& all() const
    {
        return all_;
    }

    // By default an executable wins if a library has the same name; with prefer_exe=false
    // (for 'export') a library wins instead.
    std::shared_ptr<Target> find(const std::string& name, bool prefer_exe = true) const
    {
        std::shared_ptr<Target> other;
        for (const auto& t : all_)
        {
            if (t->name() != name)
            {
                continue;
            }
            if ((t->kind() == Kind::Executable) == prefer_exe)
            {
                return t;
            }
            if (!other)
            {
                other = t;
            }
        }
        return other;
    }

    // obj/<name>, or obj/<name>.<kind> if another kind of target has the same name
    std::string object_dir_name(const Target& t) const
    {
        for (const auto& other : all_)
        {
            if (other.get() != &t && other->name() == t.name())
            {
                const char* kinds[] = {"exe", "lib", "shared", "header"};
                return t.name() + "." + kinds[static_cast<int>(t.kind())];
            }
        }
        return t.name();
    }

    // Exits with the cycle if targets link each other in a circle.
    void check_cycles() const
    {
        std::unordered_map<const Target*, int> state; // 0 = unseen, 1 = visiting, 2 = done
        std::vector<const Target*> stack;
        std::function<void(const Target&)> dfs = [&](const Target& t) {
            state[&t] = 1;
            stack.push_back(&t);
            for (const auto& dep : t.deps())
            {
                int s = state[dep.get()];
                if (s == 1)
                {
                    auto it = std::find(stack.begin(), stack.end(), dep.get());
                    std::vector<std::string> cycle;
                    for (; it != stack.end(); ++it)
                    {
                        cycle.push_back((*it)->name());
                    }
                    cycle.push_back(dep->name());
                    console().error("cyclic target dependency: " + join(cycle, " → "));
                    std::exit(1);
                }
                if (s == 0)
                {
                    dfs(*dep);
                }
            }
            stack.pop_back();
            state[&t] = 2;
        };
        for (const auto& t : all_)
        {
            if (state[t.get()] == 0)
            {
                dfs(*t);
            }
        }
    }

  private:
    std::vector<std::shared_ptr<Target>> all_;
};

inline std::string str_lower_if_windows(std::string s)
{
    return target_windows ? str_lower(std::move(s)) : s;
}

// The C++ standard library and other system headers don't count as tracked headers: only
// files inside the project or below one of the extra roots, like -MMD.
inline bool inside_project(const std::string& path, const std::vector<std::string>& extra_roots = {})
{
    fs::path p(path);
    if (p.is_relative() && !p.has_root_name())
    {
        return true;
    }
    static const std::string root = str_lower_if_windows(fs::current_path().generic_string() + "/");
    std::string norm = str_lower_if_windows(p.lexically_normal().generic_string());
    if (norm.starts_with(root))
    {
        return true;
    }
    return std::any_of(extra_roots.begin(), extra_roots.end(),
                       [&](const std::string& extra) { return norm.starts_with(extra); });
}

// build/release, or build/release-clang++ for a compiler chosen with --cxx (or always
// with Build::compiler_in_build_dir), plus any script options marked affects_build_dir.
inline std::string profile_dir_name(const std::vector<std::string>& profiles, const std::string& cxx,
                                    const std::vector<std::string>& tags = {})
{
    std::vector<std::string> parts = profiles;
    append(parts, tags);
    std::vector<std::string> compiler, flags;
    split_compiler_spec(cxx, compiler, flags);
    if (!compiler.empty())
    {
        parts.push_back(file_name_from(fs::path(compiler.back()).filename().string()));
    }
    return join(parts, "-");
}

// Where the outputs of one profile go and how they are named.
struct Layout
{
    fs::path out_dir;                            // build/<profiles>[-compiler]
    std::function<const Toolchain&()> toolchain; // detected on first use
    const Targets* targets = nullptr;

    fs::path cache_file() const
    {
        return out_dir / ".nobcpp_cache";
    }

    std::string obj_dir() const
    {
        return (out_dir / "obj").generic_string() + "/";
    }

    fs::path output(const Target& t) const
    {
        return out_dir / (t.output_name.empty() ? toolchain().output_name(t.name(), t.kind()) : t.output_name);
    }

    // The file to link against: for the dll of an msvc like compiler that is its import library.
    fs::path link_file(const Target& t) const
    {
        const bool import_lib = t.kind() == Kind::SharedLib && toolchain().msvc_like();
        return import_lib ? out_dir / (t.name() + ".lib") : output(t);
    }

    // Object paths only depend on the source's own path (relative to the project, or
    // "imgui/..." for fetched sources), so adding or removing other files never moves
    // objects (which would mean recompiling them and losing their timings).
    fs::path object(const Target& t, const fs::path& src) const
    {
        fs::path file;
        for (const auto& part : fs::path(source_display_path(src)).lexically_normal().relative_path())
        {
            if (!part.empty() && part != ".")
            {
                file /= part == ".." ? fs::path("__") : part;
            }
        }
        return out_dir / "obj" / targets->object_dir_name(t) / (file.string() + toolchain().obj_ext());
    }
};

inline const Language* language_for(const std::vector<Language>& languages, const fs::path& src)
{
    for (const auto& lang : languages)
    {
        if (contains(lang.extensions, src.extension().string()))
        {
            return &lang;
        }
    }
    return nullptr;
}

// gcc style command line for a Language's compiler
inline std::vector<std::string> language_compile_command(const Language& lang, const Flags& f, const std::string& src,
                                                         const std::string& obj, const std::string& depfile, bool pic)
{
    std::vector<std::string> cmd = lang.compiler;
    if (lang.inherit_flags)
    {
        if (f.std)
        {
            cmd.push_back("-std=c++" + std::to_string(*f.std));
        }
        if (f.opt)
        {
            cmd.push_back(gcc_opt_flag(*f.opt == Opt::Og ? Opt::O1 : *f.opt)); // no -Og everywhere
        }
        if (f.debug_info.value_or(false))
        {
            cmd.push_back("-g");
        }
        append_gcc_preprocessor_flags(cmd, f);
    }
    if (pic && !target_windows)
    {
        bool nvcc = fs::path(lang.compiler.back()).stem().string() == "nvcc";
        cmd.push_back(nvcc ? "-Xcompiler=-fPIC" : "-fPIC");
    }
    append(cmd, lang.flags);
    cmd = dedupe_flags(cmd);
    append(cmd, {"-MD", "-MF", depfile, "-c", src, "-o", obj});
    return cmd;
}

inline std::string short_name(const Job& job)
{
    return fs::path(job.display).filename().string();
}

inline std::string counts_text(int errors, int warnings)
{
    std::vector<std::string> parts;
    if (errors)
    {
        parts.push_back(console().red(quantity(errors, "error")));
    }
    if (warnings)
    {
        parts.push_back(console().yellow(quantity(warnings, "warning")));
    }
    return join(parts, ", ");
}

// A bar of `width` characters, filled up to `fraction`.
inline std::string bar_text(double fraction, int width, const char* empty)
{
    const int filled = static_cast<int>(fraction * width + 0.5);
    std::string bar;
    for (int i = 0; i < width; ++i)
    {
        bar += i < filled ? "█" : empty;
    }
    return bar;
}

// ----------------------------------------------------------------------------------
// Planning: targets -> jobs
// ----------------------------------------------------------------------------------

// The jobs of one build and their dependencies, made by Planner::plan(). Jobs come in
// dependency order: a job's dependencies have smaller indices.
struct JobGraph
{
    std::vector<Job> jobs;
    std::unordered_map<std::string, int> by_output;
    bool timing_known = false; // estimates are seconds (else relative file size weights)
};

// `targets` and everything they need when they are linked, dependents before their
// dependencies (GNU ld resolves static archives left to right). Dependencies of shared
// libraries are left out, they are already linked into them; `with_shared_deps` keeps them
// for the shared libraries among `targets` themselves.
inline std::vector<const Target*> link_order(const std::vector<std::shared_ptr<Target>>& targets,
                                             bool with_shared_deps = false)
{
    std::vector<const Target*> order;
    std::set<const Target*> seen;
    std::function<void(const std::vector<std::shared_ptr<Target>>&, bool)> visit =
        [&](const std::vector<std::shared_ptr<Target>>& deps, bool enter_shared) {
            for (auto it = deps.rbegin(); it != deps.rend(); ++it)
            {
                const Target& t = **it;
                if (t.kind() == Kind::Executable || !seen.insert(&t).second)
                {
                    continue;
                }
                if (enter_shared || t.kind() != Kind::SharedLib)
                {
                    visit(t.deps(), false);
                }
                order.push_back(&t);
            }
        };
    visit(targets, with_shared_deps);
    std::reverse(order.begin(), order.end());
    return order;
}

// Turns targets into jobs: their command lines, which job waits for which, whether a
// job has to run (command hash and file times against the Cache) and how long it
// probably takes. Reads the file system and the cache, changes nothing.
class Planner
{
  public:
    struct Settings
    {
        const Toolchain& toolchain;
        const Flags& global;  // Build::flags
        const Flags& profile; // the active profiles, merged
        const Layout& layout;
        const Targets& targets;
        const std::vector<Language>& languages;
        const Cache& cache;
    };

    explicit Planner(const Settings& settings) : s_(settings)
    {
    }

    // Plans `roots` and everything they link, or all targets if `roots` is empty. A Planner
    // is made for one plan.
    JobGraph plan(const std::vector<std::shared_ptr<Target>>& roots)
    {
        for (const auto& [output, e] : s_.cache.entries)
        {
            entry_by_display_[e.display] = &e;
        }
        for (const auto& t : s_.targets.all())
        {
            if (t->kind() == Kind::SharedLib)
            {
                mark_pic(*t);
            }
        }
        s_.targets.check_cycles();
        for (const auto& t : roots.empty() ? s_.targets.all() : roots)
        {
            plan_target(*t);
        }
        estimate_unknown_durations();
        take_memory_from_other_profiles();
        // jobs are created in dependency order, so walk backwards for critical paths
        for (auto job = graph_.jobs.rbegin(); job != graph_.jobs.rend(); ++job)
        {
            double longest = 0;
            for (int d : job->dependents)
            {
                if (graph_.jobs[d].dirty)
                {
                    longest = std::max(longest, graph_.jobs[d].priority);
                }
            }
            job->priority = job->estimate + longest;
        }
        return std::move(graph_);
    }

  private:
    Settings s_;
    JobGraph graph_;
    std::unordered_map<const Target*, int> job_by_target_; // -1: nothing to build
    std::unordered_map<const Target*, std::vector<int>> command_jobs_;
    std::set<const Target*> pic_targets_; // shared libs and everything linked into them
    std::unordered_map<std::string, const CacheEntry*> entry_by_display_;
    std::unordered_map<std::string, std::optional<fs::file_time_type>> mtimes_;

    void mark_pic(const Target& t)
    {
        if (t.kind() != Kind::Executable && pic_targets_.insert(&t).second)
        {
            for (const auto& dep : t.deps())
            {
                mark_pic(*dep);
            }
        }
    }

    std::optional<fs::file_time_type> cached_mtime(const std::string& path)
    {
        auto [it, inserted] = mtimes_.try_emplace(path);
        if (inserted)
        {
            it->second = file_mtime(path);
        }
        return it->second;
    }

    // The job that writes `path`, -1 if none of the jobs planned so far does.
    int producer(const std::string& path) const
    {
        auto it = graph_.by_output.find(path);
        return it == graph_.by_output.end() ? -1 : it->second;
    }

    bool is_dirty(const Job& job)
    {
        // Commands only order jobs: their outputs are not inputs of a link, unless a dirty
        // command overwrites one of this job's inputs or tracked headers.
        std::set<std::string> overwritten;
        for (int d : job.deps)
        {
            const Job& dep = graph_.jobs[d];
            if (!dep.dirty)
            {
                continue;
            }
            if (dep.type != JobType::Command)
            {
                return true;
            }
            overwritten.insert(absolute_path(dep.output));
            for (const auto& output : dep.extra_outputs)
            {
                overwritten.insert(absolute_path(output));
            }
        }
        auto it = s_.cache.entries.find(job.output);
        if (it == s_.cache.entries.end() || it->second.hash != hash_args(job.args))
        {
            return true;
        }
        const CacheEntry& entry = it->second;
        auto missing = [&](const std::string& output) { return !cached_mtime(output); };
        auto newer = [&](const std::string& input) {
            if (!overwritten.empty() && overwritten.contains(absolute_path(input)))
            {
                return true;
            }
            auto t = cached_mtime(input);
            // a missing input (deleted header) forces a recompile instead of crashing
            return !t || t->time_since_epoch().count() > entry.stamp;
        };
        return missing(job.output) || std::any_of(job.extra_outputs.begin(), job.extra_outputs.end(), missing) ||
               std::any_of(job.inputs.begin(), job.inputs.end(), newer) ||
               std::any_of(entry.deps.begin(), entry.deps.end(), newer);
    }

    int add_job(Job job)
    {
        if (auto it = s_.cache.entries.find(job.output); it != s_.cache.entries.end())
        {
            job.estimate = it->second.seconds;
            job.memory = it->second.memory;
            job.has_history = true;
        }
        else if (auto by_source = entry_by_display_.find(job.display); by_source != entry_by_display_.end())
        {
            // same source, different output path (e.g. after nobcpp changed the object
            // layout): its duration is still the best estimate
            job.estimate = by_source->second->seconds;
            job.memory = by_source->second->memory;
            job.has_history = true;
        }
        job.dirty = is_dirty(job);
        int id = static_cast<int>(graph_.jobs.size());
        for (int d : job.deps)
        {
            graph_.jobs[d].dependents.push_back(id);
        }
        graph_.by_output[job.output] = id;
        graph_.jobs.push_back(std::move(job));
        return id;
    }

    int plan_target(const Target& t)
    {
        if (auto it = job_by_target_.find(&t); it != job_by_target_.end())
        {
            return it->second;
        }
        const std::vector<const Target*> link_deps = link_order(t.deps());

        std::vector<int> deps;         // of this target's archive or link
        std::vector<int> compile_deps; // commands, e.g. generating headers: own and linked targets'
        for (const Target* dep : link_deps)
        {
            if (int id = plan_target(*dep); id >= 0)
            {
                deps.push_back(id);
            }
            append(compile_deps, command_jobs_[dep]);
        }
        for (const auto& dep : t.deps())
        {
            if (dep->kind() == Kind::Executable) // a tool: the commands that run it wait for it
            {
                plan_target(*dep);
            }
        }
        command_jobs_[&t] = plan_commands(t, compile_deps);
        append(compile_deps, command_jobs_[&t]);
        append(deps, compile_deps);

        int id = -1;
        if (t.kind() != Kind::HeaderOnly)
        {
            const Flags f = merged_flags(t, link_deps);
            std::vector<std::string> inputs;
            plan_compiles(t, f, compile_deps, deps, inputs);
            id = plan_output(t, f, link_deps, std::move(deps), std::move(inputs));
        }
        else if (!t.sources().empty())
        {
            console().warning("sources of header only target '" + t.name() + "' are ignored");
        }
        job_by_target_[&t] = id;
        return id;
    }

    Flags merged_flags(const Target& t, const std::vector<const Target*>& link_deps) const
    {
        // global -> profile -> public flags of dependencies -> own flags: the more
        // specific setting wins, like a target_compile_options() in CMake
        Flags f = s_.global;
        f.merge(s_.profile);
        for (auto it = link_deps.rbegin(); it != link_deps.rend(); ++it)
        {
            f.merge((*it)->public_flags);
        }
        f.merge(t.public_flags);
        f.merge(t.flags);

        // Libraries the other way round, dependents before dependencies (see link_order()).
        std::vector<const Flags*> link_flags = {&t.flags, &t.public_flags};
        for (const Target* dep : link_deps)
        {
            link_flags.push_back(&dep->public_flags);
        }
        append(link_flags, {&s_.profile, &s_.global});
        f.link_flags.clear();
        f.libs.clear();
        for (const Flags* from : link_flags)
        {
            append(f.link_flags, from->link_flags);
            append(f.libs, from->libs);
        }
        return f;
    }

    std::vector<int> plan_commands(const Target& t, const std::vector<int>& dep_command_jobs)
    {
        std::vector<int> ids;
        for (const auto& cmd : t.commands())
        {
            if (cmd.outputs.empty())
            {
                console().error("a command of '" + t.name() + "' has no outputs");
                std::exit(1);
            }
            Job job;
            job.type = JobType::Command;
            job.args = cmd.args;
            job.inputs = cmd.inputs;
            if (cmd.tool)
            {
                job.args.insert(job.args.begin(), s_.layout.output(*cmd.tool).string());
            }
            // the program it runs is an input too, if this build makes it
            const std::string program = job.args.empty() ? "" : fs::path(job.args[0]).generic_string();
            if (producer(program) >= 0 && !contains(job.inputs, program))
            {
                job.inputs.push_back(program);
            }
            job.output = cmd.outputs[0];
            job.extra_outputs.assign(cmd.outputs.begin() + 1, cmd.outputs.end());
            job.deps = dep_command_jobs;
            // An input that another (already planned) job produces, e.g. a linked library of a
            // dependency, is waited for: commands can post-process build results.
            for (const auto& in : job.inputs)
            {
                if (int id = producer(in); id >= 0 && !contains(job.deps, id))
                {
                    job.deps.push_back(id);
                }
            }
            job.display = cmd.inputs.empty() ? job.output : source_display_path(cmd.inputs[0]);
            if (producer(job.output) >= 0)
            {
                console().error("'" + job.output + "' is the output of two commands");
                std::exit(1);
            }
            ids.push_back(add_job(std::move(job)));
        }
        return ids;
    }

    // Adds the compile jobs to `deps` and their objects to `inputs`.
    void plan_compiles(const Target& t, const Flags& f, const std::vector<int>& compile_deps, std::vector<int>& deps,
                       std::vector<std::string>& inputs)
    {
        const bool pic = pic_targets_.contains(&t);
        for (const auto& src : t.sources())
        {
            Job job;
            job.type = JobType::Compile;
            job.display = source_display_path(src);
            job.source = src.generic_string();
            job.output = s_.layout.object(t, src).generic_string();
            job.depfile = job.output + ".d";
            const Language* lang = language_for(s_.languages, src);
            job.foreign = lang != nullptr;
            job.args = lang ? language_compile_command(*lang, f, job.source, job.output, job.depfile, pic)
                            : s_.toolchain.compile_command(f, job.source, job.output, job.depfile, pic);
            job.inputs = {job.source};
            job.deps = compile_deps;
            if (producer(job.output) >= 0)
            {
                console().error("source '" + job.display + "' added twice to target '" + t.name() + "'");
                std::exit(1);
            }
            inputs.push_back(job.output);
            deps.push_back(add_job(std::move(job)));
        }
    }

    // The archive or link of a target.
    int plan_output(const Target& t, const Flags& f, const std::vector<const Target*>& link_deps, std::vector<int> deps,
                    std::vector<std::string> inputs)
    {
        const Toolchain& tc = s_.toolchain;
        auto wait_for_producer = [&](const std::string& path) {
            const int id = producer(path);
            if (id >= 0)
            {
                deps.push_back(id);
            }
            return id >= 0;
        };
        // objects that become part of this target (made by commands, prebuilt, ...)
        auto add_objects = [&](const Target& owner) {
            for (const auto& object : owner.objects())
            {
                inputs.push_back(object);
                wait_for_producer(object);
            }
        };
        add_objects(t);
        if (t.sources().empty() && t.deferred_paths().empty() && t.objects().empty())
        {
            console().warning("target '" + t.name() + "' has no sources");
        }

        Job job;
        job.output = s_.layout.output(t).generic_string();
        job.display = job.output;
        if (t.kind() == Kind::StaticLib)
        {
            job.type = JobType::Archive;
            job.args = tc.archive_command(inputs, job.output);
        }
        else
        {
            bool needs_rpath = false;
            for (const Target* dep : link_deps)
            {
                if (dep->kind() == Kind::HeaderOnly) // nothing to link but its objects
                {
                    add_objects(*dep);
                    continue;
                }
                inputs.push_back(s_.layout.link_file(*dep).generic_string());
                needs_rpath |= dep->kind() == Kind::SharedLib;
            }
            job.type = JobType::Link;
            job.args = tc.link_command(f, t.kind(), inputs, job.output, needs_rpath);
            // files among the link flags (imported libraries, objects) are inputs too:
            // when one changes, the link reruns
            for (const auto& flag : f.link_flags)
            {
                if (tc.is_link_file(flag) && !contains(inputs, flag) && (wait_for_producer(flag) || cached_mtime(flag)))
                {
                    inputs.push_back(flag);
                }
            }
        }
        job.inputs = std::move(inputs);
        job.deps = std::move(deps);
        return add_job(std::move(job));
    }

    // The first build of a profile: other profiles (release, asan, ...) know roughly how much
    // memory the same files and links need.
    void take_memory_from_other_profiles()
    {
        auto wanted = [](const Job& j) { return j.dirty && j.memory == 0 && !j.args.empty(); };
        if (std::none_of(graph_.jobs.begin(), graph_.jobs.end(), wanted))
        {
            return;
        }
        // sources by their name, outputs by their path inside the profile's directory
        auto key = [](const std::string& display, const fs::path& dir) {
            const std::string prefix = dir.generic_string() + "/";
            return display.starts_with(prefix) ? display.substr(prefix.size()) : display;
        };
        std::unordered_map<std::string, uint64_t> known;
        std::error_code ec;
        for (const auto& dir : fs::directory_iterator(s_.layout.out_dir.parent_path(), ec))
        {
            const fs::path file = dir.path() / s_.layout.cache_file().filename();
            if (dir.path() == s_.layout.out_dir || !fs::exists(file, ec))
            {
                continue;
            }
            Cache other;
            other.load(file);
            for (const auto& [output, e] : other.entries)
            {
                uint64_t& memory = known[key(e.display, dir.path())];
                memory = std::max(memory, e.memory);
            }
        }
        for (auto& j : graph_.jobs)
        {
            if (auto it = known.find(key(j.display, s_.layout.out_dir)); wanted(j) && it != known.end())
            {
                j.memory = it->second;
            }
        }
    }

    // Files without a recorded time (new, or never compiled successfully) are estimated
    // from their size with a model fitted to all timed files (see SizeModel). With no
    // timing at all, estimates become relative weights (size^0.25) for the progress bar
    // and no time is predicted until the build itself has timed some files.
    void estimate_unknown_durations()
    {
        auto weight = [](const Job& j) { return std::pow(std::max<double>(j.source_bytes, 1.0), 0.25); };
        std::vector<std::pair<double, double>> samples;
        double weight_sum = 0;
        int compiles = 0;
        // links, archives [0] and commands [1] without history: the average of their kind
        double sums[2] = {0, 0};
        int counts[2] = {0, 0};
        for (auto& j : graph_.jobs)
        {
            if (j.type == JobType::Compile)
            {
                std::error_code ec;
                const uintmax_t size = fs::file_size(j.source, ec);
                j.source_bytes = ec ? 0 : size;
                weight_sum += weight(j);
                ++compiles;
                if (j.has_history && j.source_bytes > 0)
                {
                    samples.emplace_back(j.source_bytes, j.estimate);
                }
            }
            else if (j.has_history)
            {
                const int kind = j.type == JobType::Command ? 1 : 0;
                sums[kind] += j.estimate;
                counts[kind]++;
            }
        }
        const SizeModel model = SizeModel::fit(samples);
        graph_.timing_known = model.valid();
        const double mean_weight = compiles ? weight_sum / compiles : 1.0;

        for (auto& j : graph_.jobs)
        {
            const int kind = j.type == JobType::Command ? 1 : 0;
            const double factor = kind == 1 ? 0.1 : 0.3; // relative to a compile
            if (!graph_.timing_known)
            {
                j.estimate = j.type == JobType::Compile ? weight(j) : factor * mean_weight;
                j.has_history = false;
            }
            else if (j.has_history)
            {
                continue;
            }
            else if (j.type == JobType::Compile)
            {
                j.estimate = model.predict(static_cast<double>(j.source_bytes));
            }
            else
            {
                j.estimate = counts[kind] ? sums[kind] / counts[kind] : factor * model.a;
            }
        }
    }
};

// ----------------------------------------------------------------------------------
// Execution: runs the dirty jobs of a JobGraph
// ----------------------------------------------------------------------------------

class Executor
{
  public:
    struct Settings
    {
        const Toolchain& toolchain;
        int jobs = 0; // 0: number of cores
        bool verbose = false;
        bool fail_fast = false;
        std::optional<uint64_t> max_ram{}; // bytes, 0: no limit, null: what is available
    };

    struct Result
    {
        bool ok = true;
        double wall = 0;
        int threads = 0;
        std::optional<double> forecast; // predicted wall time, if every job was timed before
        uint64_t memory_limit = 0;      // bytes, 0: none
        bool waited_for_memory = false; // cores were idle because of it
    };

    Executor(JobGraph& graph, const Settings& settings) : graph_(graph), s_(settings)
    {
    }

    // Runs all dirty jobs, the longest remaining chain first. Fills each job's state,
    // output, diagnostics and duration. An Executor is made for one run.
    Result run()
    {
        Result result;
        double critical = 0;
        for (int id = 0; id < static_cast<int>(graph_.jobs.size()); ++id)
        {
            Job& j = graph_.jobs[id];
            j.state = j.dirty ? JobState::Pending : JobState::UpToDate;
            if (!j.dirty)
            {
                continue;
            }
            todo_.push_back(id);
            total_estimate_ += j.estimate;
            critical = std::max(critical, j.priority);
            j.pending_deps = static_cast<int>(
                std::count_if(j.deps.begin(), j.deps.end(), [&](int d) { return graph_.jobs[d].dirty; }));
            if (j.pending_deps == 0)
            {
                ready_.insert(id);
            }
        }
        if (todo_.empty())
        {
            return result;
        }
        for (const Job& j : graph_.jobs)
        {
            if (j.memory > 0)
            {
                add_memory_sample(j.type, j.memory);
            }
        }
        const std::optional<FreeMemory> free = free_memory();
        memory_limit_ = s_.max_ram.value_or(free ? free->ram : 0);

        outstanding_ = static_cast<int>(todo_.size());
        const int cores = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
        parallel_ = std::min(s_.jobs > 0 ? s_.jobs : cores, outstanding_);
        result.threads = parallel_;
        if (graph_.timing_known)
        {
            double memory_seconds = 0;
            for (int id : todo_)
            {
                memory_seconds += memory_time(graph_.jobs[id], graph_.jobs[id].estimate);
            }
            result.forecast = remaining_time(total_estimate_, critical, outstanding_, memory_seconds);
        }

        start_ = SteadyClock::now();
        std::vector<std::thread> pool;
        for (int i = 0; i < parallel_; ++i)
        {
            pool.emplace_back([this] { work(); });
        }
        {
            // this thread only draws the progress bar
            std::unique_lock<std::mutex> lock(mutex_);
            while (outstanding_ > 0 && !(stop_ && running_ == 0))
            {
                if (console().tty())
                {
                    console().set_status(render_status());
                }
                changed_.wait_for(lock, std::chrono::milliseconds(100));
                if (waiting_for_memory_)
                {
                    changed_.notify_all(); // another program may have freed some
                }
            }
            stop_ = true;
        }
        changed_.notify_all();
        for (auto& t : pool)
        {
            t.join();
        }
        console().clear_status();
        result.wall = seconds_since(start_);
        result.memory_limit = memory_limit_;
        result.waited_for_memory = waited_for_memory_;

        for (int id : todo_)
        {
            if (graph_.jobs[id].state == JobState::Pending)
            {
                graph_.jobs[id].state = JobState::Skipped; // --fail-fast
            }
        }
        result.ok = !any_failed_;
        return result;
    }

  private:
    struct ByPriority // the most urgent first
    {
        const JobGraph& graph;
        bool operator()(int a, int b) const
        {
            const double pa = graph.jobs[a].priority, pb = graph.jobs[b].priority;
            return pa != pb ? pa > pb : a < b;
        }
    };

    JobGraph& graph_;
    Settings s_;
    std::vector<int> todo_; // the dirty jobs
    int parallel_ = 1;
    double total_estimate_ = 0;
    SteadyClock::time_point start_;

    std::mutex mutex_; // guards everything below and the states of the jobs
    std::condition_variable changed_;
    std::set<int, ByPriority> ready_{ByPriority{graph_}}; // jobs that can start
    int outstanding_ = 0;                                 // jobs neither finished nor skipped
    int finished_ = 0;
    int running_ = 0;
    double done_estimate_ = 0;
    bool stop_ = false; // start no more jobs
    bool any_failed_ = false;

    uint64_t memory_limit_ = 0;                         // bytes, 0: none
    uint64_t reserved_ = 0;                             // expected peaks of the running jobs
    std::map<JobType, std::vector<uint64_t>> measured_; // sorted peaks, see expected_memory()
    uint64_t free_now_ = 0;                             // see free_now()
    SteadyClock::time_point free_now_read_;
    bool waiting_for_memory_ = false; // right now
    bool waited_for_memory_ = false;  // at some point

    void add_memory_sample(JobType type, uint64_t memory)
    {
        auto& samples = measured_[type];
        samples.insert(std::upper_bound(samples.begin(), samples.end(), memory), memory);
    }

    // The peak memory a job will probably need. If it never ran: more than 90% of the jobs of
    // its kind did, and while only a few are known (small files finish first) at least 512 MB.
    uint64_t expected_memory(const Job& job) const
    {
        if (job.memory > 0)
        {
            return job.memory;
        }
        const bool big = job.type == JobType::Compile || job.type == JobType::Link;
        const auto it = measured_.find(job.type);
        const size_t count = it == measured_.end() ? 0 : it->second.size();
        const uint64_t high = count ? it->second[count * 9 / 10] : 0;
        return big && count < 20 ? std::max<uint64_t>(high, 512 << 20) : high;
    }

    // Free memory of the system, other programs included. Swap only counts if the user gave a
    // limit: then they decided how much to use.
    uint64_t free_now()
    {
        if (free_now_ == 0 || seconds_since(free_now_read_) > 0.05)
        {
            const std::optional<FreeMemory> free = free_memory();
            free_now_ = !free ? UINT64_MAX : free->ram + (s_.max_ram ? free->swap : 0);
            free_now_read_ = SteadyClock::now();
        }
        return free_now_;
    }

    // Called with the mutex held: the most urgent job that fits into memory next to the running
    // ones, or -1. When nothing runs, any job may start, or one above the limit never could.
    int next_job()
    {
        waiting_for_memory_ = false;
        if (ready_.empty())
        {
            return -1;
        }
        if (memory_limit_ == 0 || running_ == 0)
        {
            return *ready_.begin();
        }
        const uint64_t unreserved = memory_limit_ > reserved_ ? memory_limit_ - reserved_ : 0;
        const uint64_t room = std::min(unreserved, free_now());
        const auto fits = std::find_if(ready_.begin(), ready_.end(),
                                       [&](int id) { return expected_memory(graph_.jobs[id]) <= room; });
        waiting_for_memory_ = fits == ready_.end();
        waited_for_memory_ |= waiting_for_memory_;
        return waiting_for_memory_ ? -1 : *fits;
    }

    // What every worker thread does.
    void work()
    {
        std::unique_lock<std::mutex> lock(mutex_);
        while (true)
        {
            int id = -1;
            changed_.wait(lock, [&] { return stop_ || outstanding_ == 0 || (id = next_job()) >= 0; });
            if (id < 0 || stop_)
            {
                return;
            }
            ready_.erase(id);
            Job& job = graph_.jobs[id];
            const uint64_t reserved = expected_memory(job);
            reserved_ += reserved;
            job.state = JobState::Running;
            job.started = SteadyClock::now();
            ++running_;
            lock.unlock();

            run_job(job);

            lock.lock();
            --running_;
            reserved_ -= reserved;
            finish(id);
            changed_.notify_all();
        }
    }

    // Called with the mutex held: makes the dependents of a finished job ready, or skips them.
    void finish(int id)
    {
        Job& job = graph_.jobs[id];
        const bool ok = job.result.exit_code == 0;
        job.state = ok ? JobState::Done : JobState::Failed;
        --outstanding_;
        ++finished_;
        done_estimate_ += job.estimate;
        if (ok)
        {
            if (job.result.peak_memory > 0)
            {
                add_memory_sample(job.type, job.result.peak_memory);
            }
            for (int d : job.dependents)
            {
                Job& dep = graph_.jobs[d];
                if (dep.state == JobState::Pending && --dep.pending_deps == 0)
                {
                    ready_.insert(d);
                }
            }
        }
        else
        {
            any_failed_ = true;
            stop_ |= s_.fail_fast;
            skip_dependents(id);
        }
        // One line per job when not on a terminal (CI logs) or when verbose,
        // on a terminal only failures are announced, details come at the end.
        if (!console().tty() || s_.verbose || !ok)
        {
            print_finished(job, ok);
        }
    }

    void skip_dependents(int id)
    {
        for (int d : graph_.jobs[id].dependents)
        {
            Job& dep = graph_.jobs[d];
            if (dep.state == JobState::Pending)
            {
                dep.state = JobState::Skipped;
                --outstanding_;
                skip_dependents(d);
            }
        }
    }

    void print_finished(const Job& job, bool ok) const
    {
        auto& c = console();
        const std::string total = std::to_string(todo_.size());
        std::string line = c.dim(strprintf("[%*d/%s] ", static_cast<int>(total.size()), finished_, total.c_str()));
        line += (ok ? "" : c.red("FAILED ")) + job.display + c.dim("  " + format_duration(job.seconds));
        if (job.errors || job.warnings)
        {
            line += "  " + counts_text(ok ? 0 : job.errors, job.warnings);
        }
        line += "\n";
        if (s_.verbose)
        {
            line += c.dim(join(job.args, " ")) + "\n";
        }
        c.print(line);
    }

    std::vector<std::string> final_args(const Job& job) const
    {
        std::vector<std::string> args = job.args;
        // only the compiler driver understands them, `ar`/`lib` would choke on them
        if (console().color() && !job.foreign && (job.type == JobType::Compile || job.type == JobType::Link))
        {
            append(args, s_.toolchain.color_flags());
        }
#ifdef _WIN32
        // CreateProcess is limited to 32k characters, use a response file
        if (windows_command_line(args).size() > 30000)
        {
            size_t prefix = s_.toolchain.cxx.size();
            if (job.type == JobType::Archive)
            {
                prefix = 1;
            }
            std::string rsp = job.output + ".rsp";
            std::ofstream out(rsp, std::ios::trunc);
            for (size_t i = prefix; i < args.size(); ++i)
            {
                if (s_.toolchain.msvc_like())
                {
                    out << quote_arg_windows(args[i]) << "\n";
                }
                else
                {
                    std::string quoted = "\"";
                    for (char ch : args[i])
                    {
                        if (ch == '\\' || ch == '"')
                        {
                            quoted += '\\';
                        }
                        quoted += ch;
                    }
                    out << quoted << "\"\n";
                }
            }
            args.resize(prefix);
            args.push_back("@" + rsp);
        }
#endif
        return args;
    }

    void run_job(Job& job)
    {
        std::error_code ec;
        fs::create_directories(fs::path(job.output).parent_path(), ec);
        if (job.type == JobType::Archive)
        {
            fs::remove(job.output, ec); // `ar rcs` would keep members of deleted sources
        }
        job.stamp = file_clock_now();
        const auto start = SteadyClock::now();
        if (job.type == JobType::Command && job.args.empty())
        {
            fs::copy_file(job.inputs[0], job.output, fs::copy_options::overwrite_existing, ec);
            job.result = {ec ? 1 : 0, ec ? "copying " + job.inputs[0] + " failed: " + ec.message() + "\n" : "", true};
        }
        else
        {
            job.result = run_capture(final_args(job));
        }
        job.seconds = seconds_since(start);

        if (job.type == JobType::Compile && s_.toolchain.msvc_like())
        {
            read_show_includes(job);
        }
        else
        {
            job.diagnostics = job.result.output;
        }
        if (job.type == JobType::Compile && job.result.exit_code == 0)
        {
            // cl writes none, but compilers of other languages do
            append(job.discovered_deps, parse_depfile(read_file(job.depfile).value_or("")));
            fs::remove(job.depfile, ec);
        }
        count_diagnostics(job.diagnostics, job.errors, job.warnings);
        if (job.result.exit_code != 0 && job.errors == 0)
        {
            job.errors = 1;
        }
    }

    // Splits the output of cl /showIncludes into included headers and diagnostics.
    static void read_show_includes(Job& job)
    {
        constexpr std::string_view prefix = "Note: including file:";
        const std::string source_name = fs::path(job.source).filename().string();
        bool first = true;
        for (const std::string& line : split_lines(job.result.output))
        {
            if (line.starts_with(prefix))
            {
                const size_t path = line.find_first_not_of(' ', prefix.size());
                if (path != std::string::npos)
                {
                    job.discovered_deps.push_back(line.substr(path));
                }
            }
            else if (!(first && line == source_name)) // cl echoes the source name
            {
                job.diagnostics += line + "\n";
            }
            first = false;
        }
    }

    struct Forecast
    {
        double seconds;  // until the build is done
        bool from_sizes; // (partly) estimated from file sizes, not from recorded times
    };

    // The remaining time if `work` seconds of jobs are left, of which `longest` can't run in
    // parallel, and the memory limit alone makes them take `memory_seconds`.
    double remaining_time(double work, double longest, int unfinished, double memory_seconds = 0) const
    {
        return std::max({work / std::max(1, std::min(parallel_, unfinished)), longest, memory_seconds, 0.0});
    }

    // How long a job occupies the whole memory limit: 10s with a tenth of it count as 1s.
    double memory_time(const Job& job, double seconds) const
    {
        const double share = memory_limit_ ? static_cast<double>(expected_memory(job)) / memory_limit_ : 0;
        return seconds * std::min(share, 1.0);
    }

    static bool is_unfinished(const Job& j)
    {
        return j.state == JobState::Pending || j.state == JobState::Running;
    }

    // From the recorded times of all jobs.
    Forecast forecast_from_history() const
    {
        double work = total_estimate_ - done_estimate_;
        double critical = 0;
        double memory_seconds = 0;
        int unfinished = 0;
        bool from_sizes = false;
        for (int id : todo_)
        {
            const Job& j = graph_.jobs[id];
            if (!is_unfinished(j))
            {
                continue;
            }
            const double ran = j.state == JobState::Running ? seconds_since(j.started) : 0;
            work -= std::min(ran, j.estimate * 0.95);
            memory_seconds += memory_time(j, std::max(0.0, j.estimate - ran));
            critical = std::max(critical, j.priority - ran);
            from_sizes |= !j.has_history;
            ++unfinished;
        }
        return {remaining_time(work, critical, unfinished, memory_seconds), from_sizes};
    }

    // Nothing was timed before: once enough files compiled, fit the size model to this
    // build and extrapolate. The first files to finish are the fast ones, so running jobs
    // count too: one that has run for 10s takes at least that long.
    std::optional<Forecast> forecast_from_this_build() const
    {
        std::vector<std::pair<double, double>> samples;
        double sampled = 0;
        size_t compiles = 0;
        for (int id : todo_)
        {
            const Job& j = graph_.jobs[id];
            compiles += j.type == JobType::Compile;
            if (j.type == JobType::Compile && j.state == JobState::Done && j.source_bytes > 0)
            {
                samples.emplace_back(j.source_bytes, j.seconds);
                sampled += j.seconds;
            }
        }
        if (samples.size() < 3 || samples.size() * 4 < compiles)
        {
            return std::nullopt;
        }
        const SizeModel model = SizeModel::fit(samples);
        const double link_estimate = 0.3 * sampled / static_cast<double>(samples.size());
        double work = 0, longest = 0;
        int unfinished = 0;
        for (int id : todo_)
        {
            const Job& j = graph_.jobs[id];
            if (!is_unfinished(j))
            {
                continue;
            }
            double left =
                j.type == JobType::Compile ? model.predict(static_cast<double>(j.source_bytes)) : link_estimate;
            if (j.state == JobState::Running)
            {
                // past its prediction: nobody knows how long it still takes, assume a part
                // of what it already ran (long jobs tend to stay long)
                const double ran = seconds_since(j.started);
                left = left > ran ? left - ran : 0.3 * ran;
            }
            work += left;
            longest = std::max(longest, left);
            ++unfinished;
        }
        return Forecast{remaining_time(work, longest, unfinished), true};
    }

    // Called with the mutex held.
    std::string render_status() const
    {
        auto& c = console();
        const double elapsed = seconds_since(start_);
        const std::optional<Forecast> forecast =
            graph_.timing_known ? forecast_from_history() : forecast_from_this_build();
        // with recorded times: the share of the expected wall time that has passed, so the bar
        // and the remaining time agree; else the share of the (file size weighted) work
        double fraction = graph_.timing_known ? elapsed / std::max(elapsed + forecast->seconds, 1e-9)
                                              : done_estimate_ / std::max(total_estimate_, 1e-9);
        fraction = std::clamp(fraction, 0.0, 1.0);

        const std::string bar = bar_text(fraction, 24, "░");
        std::string status = c.dim("[" + std::to_string(finished_) + "/" + std::to_string(todo_.size()) + "] ") +
                             (any_failed_ ? c.red(bar) : c.green(bar)) +
                             strprintf(" %3d%%  ", static_cast<int>(fraction * 100)) + format_duration(elapsed);
        if (forecast)
        {
            // blue: from recorded times, yellow: (partly) estimated from file sizes
            const std::string text = "~" + format_duration(forecast->seconds) + " left (≈" +
                                     format_duration(elapsed + forecast->seconds) + ")";
            status += "  " + (forecast->from_sizes ? c.paint("33", text) : c.blue(text));
        }
        if (waiting_for_memory_)
        {
            status += "  " + c.yellow("waiting for memory");
        }
        std::vector<std::pair<SteadyClock::time_point, std::string>> running; // the oldest first
        for (int id : todo_)
        {
            const Job& j = graph_.jobs[id];
            if (j.state == JobState::Running)
            {
                running.emplace_back(j.started, short_name(j));
            }
        }
        std::sort(running.begin(), running.end());
        std::vector<std::string> names;
        for (const auto& [started, name] : running)
        {
            names.push_back(name);
        }
        return status + "  " + c.cyan(join(names, " "));
    }
};

// ----------------------------------------------------------------------------------
// History: what a build leaves in the Cache for the next one
// ----------------------------------------------------------------------------------

// Per job: the command hash, when it started, how long it took, the headers it read
// and its warnings; per build: the wall time. A failed job keeps the duration of its
// last successful run but is never current.
inline void record_build(Cache& cache, const JobGraph& graph, const Executor::Result& result, const Layout& layout,
                         bool full_build, const std::vector<std::string>& extra_tracked_roots = {})
{
    BuildRecord record{result.wall, 0, 0, static_cast<int>(graph.jobs.size()), result.threads};
    for (const auto& j : graph.jobs)
    {
        if (j.state == JobState::Done)
        {
            record.cpu += j.seconds;
            record.jobs_run++;
        }
    }
    if (result.ok && record.jobs_run > 0)
    {
        cache.last_build = record;
        if (full_build && record.jobs_run == record.jobs_total)
        {
            cache.last_full_build = record;
        }
    }
    // Objects of deleted source files are removed (and forgotten), only ever inside this
    // profile's obj/ directory. Outputs that are merely not part of this build stay:
    // a target that is defined conditionally (--gpu none, no Python) must find its
    // objects and timings again when it comes back. Partial builds don't plan every
    // target, only full builds clean up.
    if (full_build)
    {
        const std::string obj_dir = layout.obj_dir();
        for (auto it = cache.entries.begin(); it != cache.entries.end();)
        {
            const std::string& source = it->second.source;
            if (graph.by_output.contains(it->first) || source.empty() || fs::exists(source))
            {
                ++it;
                continue;
            }
            if (it->first.starts_with(obj_dir))
            {
                std::error_code ec;
                fs::remove(it->first, ec);
            }
            it = cache.entries.erase(it);
        }
    }
    for (const auto& j : graph.jobs)
    {
        if (j.state == JobState::Done)
        {
            CacheEntry& e = cache.entries[j.output];
            e.hash = hash_args(j.args);
            e.stamp = j.stamp;
            e.seconds = j.seconds;
            e.memory = j.result.peak_memory;
            e.display = j.display;
            e.diagnostics = has_text(j.diagnostics) ? j.diagnostics : "";
            if (j.type == JobType::Compile)
            {
                e.source = j.source;
                e.deps.clear();
                for (const auto& d : j.discovered_deps)
                {
                    if (inside_project(d, extra_tracked_roots))
                    {
                        e.deps.push_back(fs::path(d).lexically_normal().generic_string());
                    }
                }
            }
        }
        else if (j.state == JobState::Failed)
        {
            // never treat a failed output as current, but keep the duration of the
            // last successful run: a failed run says nothing about the real time
            if (auto it = cache.entries.find(j.output); it != cache.entries.end())
            {
                it->second.hash = 0;
                it->second.diagnostics.clear();
            }
        }
    }
    cache.save(layout.cache_file());
}

// ----------------------------------------------------------------------------------
// Reporting
// ----------------------------------------------------------------------------------

class Reporter
{
  public:
    // `program` as typed ("./nobcpp"), `profile` e.g. "release+asan"
    Reporter(std::string program, std::string profile, bool verbose)
        : program_(std::move(program)), profile_(std::move(profile)), verbose_(verbose)
    {
    }

    // Diagnostics of every job that ran, one atomic block per file, sorted by file.
    void diagnostics(const JobGraph& g) const
    {
        auto& c = console();
        std::vector<const Job*> noisy;
        for (const auto& j : g.jobs)
        {
            bool failed = j.state == JobState::Failed;
            if (failed || ((j.state == JobState::Done) && has_text(j.diagnostics)))
            {
                noisy.push_back(&j);
            }
        }
        std::sort(noisy.begin(), noisy.end(), [](const Job* a, const Job* b) { return a->display < b->display; });
        for (const Job* j : noisy)
        {
            bool failed = j->state == JobState::Failed;
            // the command only helps when the output alone doesn't explain the failure
            bool show_cmd = failed && (verbose_ || j->type != JobType::Compile);
            std::string block = diagnostic_block(j->display, j->diagnostics, failed ? j->errors : 0, j->warnings,
                                                 show_cmd ? join(j->args, " ") : "");
            if (failed && !j->result.started)
            {
                block += c.red("could not start the command") + "\n";
            }
            c.print(block);
        }
    }

    // Warnings of files that were not recompiled are only summarized, they are often
    // from third party headers. `warnings` replays them.
    void hidden_warnings(const JobGraph& g, const Cache& cache) const
    {
        auto& c = console();
        std::vector<std::pair<int, std::string>> files; // negative count (the most first), name
        int total = 0;
        for (const auto& j : g.jobs)
        {
            auto it = cache.entries.find(j.output);
            if (j.state != JobState::UpToDate || it == cache.entries.end())
            {
                continue;
            }
            int errors = 0, warnings = 0;
            count_diagnostics(it->second.diagnostics, errors, warnings);
            if (warnings > 0)
            {
                files.emplace_back(-warnings, j.display);
                total += warnings;
            }
        }
        if (files.empty())
        {
            return;
        }
        std::sort(files.begin(), files.end());
        std::string s = c.yellow("! ") + quantity(total, "warning") + " hidden in " +
                        quantity(files.size(), "unchanged file") +
                        c.dim(" (show with '" + program_ + " warnings [filter]')") + "\n";
        const size_t max_lines = 5;
        for (size_t i = 0; i < std::min(files.size(), max_lines); ++i)
        {
            s += c.yellow(strprintf("%6d  ", -files[i].first)) + files[i].second + "\n";
        }
        if (files.size() > max_lines)
        {
            s += c.dim("        ... and " + std::to_string(files.size() - max_lines) + " more files") + "\n";
        }
        c.print(s);
    }

    // The result line: what was built, how long it took, the slowest files.
    void summary(const JobGraph& g, const Executor::Result& r) const
    {
        auto& c = console();
        int skipped = 0, errors = 0, warnings = 0;
        double cpu = 0;
        std::vector<const Job*> done, failed;
        for (const auto& j : g.jobs)
        {
            skipped += j.state == JobState::Skipped;
            if (j.state == JobState::Done || j.state == JobState::Failed)
            {
                const bool ok = j.state == JobState::Done;
                (ok ? done : failed).push_back(&j);
                errors += ok ? 0 : j.errors;
                warnings += j.warnings;
                cpu += j.seconds;
            }
        }
        if (!r.ok)
        {
            std::sort(failed.begin(), failed.end(), [](const Job* a, const Job* b) { return a->display < b->display; });
            std::string s = "\n" + c.red("✗ build failed") + " (" + profile_ + ", " + format_duration(r.wall) +
                            "): " + counts_text(errors, warnings) + "\n";
            for (const Job* j : failed)
            {
                s += "    " + c.red("✗ ") + j->display + "  " + counts_text(j->errors, 0) + "\n";
            }
            if (skipped)
            {
                s += c.dim("    " + std::to_string(skipped) + " job(s) not run because of the failure") + "\n";
            }
            c.print(s);
            return;
        }
        if (done.empty())
        {
            c.println(c.green("✓ ") + profile_ + ": everything up to date (" + std::to_string(g.jobs.size()) +
                      " jobs)");
            return;
        }
        std::string s = "\n" + c.green("✓ ") + profile_ + ": built " + std::to_string(done.size()) + "/" +
                        std::to_string(g.jobs.size()) + " jobs in " + c.bold(format_duration(r.wall));
        if (r.forecast)
        {
            s += c.dim(" (forecast " + format_duration(*r.forecast) + ")");
        }
        if (r.wall > 0.05)
        {
            s += c.dim(strprintf(" (cpu %s, %.1fx parallel)", format_duration(cpu).c_str(), cpu / r.wall));
        }
        if (warnings)
        {
            s += ", " + counts_text(0, warnings);
        }
        s += "\n";
        if (done.size() > 2)
        {
            std::sort(done.begin(), done.end(), [](const Job* a, const Job* b) { return a->seconds > b->seconds; });
            std::vector<std::string> slow;
            for (size_t i = 0; i < 3; ++i)
            {
                slow.push_back(done[i]->display + " " + format_duration(done[i]->seconds));
            }
            s += c.dim("  slowest: " + join(slow, " · ") + "  (see '" + program_ + " stats')") + "\n";
        }
        if (r.waited_for_memory)
        {
            s += c.dim("  some jobs waited for memory (limit " + format_memory(r.memory_limit) + ", see --max-ram)") +
                 "\n";
        }
        c.print(s);
    }

    // Replays the stored output of every file, filtered by substrings of its path.
    void stored_warnings(const Cache& cache, const std::vector<std::string>& filters) const
    {
        auto& c = console();
        std::vector<const CacheEntry*> entries;
        for (const auto& [output, e] : cache.entries)
        {
            bool match = filters.empty() || std::any_of(filters.begin(), filters.end(), [&, &e = e](const auto& f) {
                             return e.display.find(f) != std::string::npos;
                         });
            if (match && !e.diagnostics.empty())
            {
                entries.push_back(&e);
            }
        }
        std::sort(entries.begin(), entries.end(), [](const auto* a, const auto* b) { return a->display < b->display; });
        int total = 0;
        for (const CacheEntry* e : entries)
        {
            int errors = 0, warnings = 0;
            count_diagnostics(e->diagnostics, errors, warnings);
            total += warnings;
            c.print(diagnostic_block(e->display, e->diagnostics, 0, warnings, ""));
        }
        if (entries.empty())
        {
            c.println(c.green("✓ ") + profile_ + ": no warnings stored" +
                      (filters.empty() ? "" : " for files matching '" + join(filters, "', '") + "'"));
            return;
        }
        c.println("\n" + c.yellow("! ") + profile_ + ": " + quantity(total, "warning") + " in " +
                  quantity(entries.size(), "file") + c.dim(" (from the last compile of each file)"));
    }

    // The table of job times and what limits the build (critical path, threads).
    void stats(const JobGraph& g, const Cache& cache, int jobs_option) const
    {
        auto& c = console();
        std::vector<const Job*> recorded;
        std::vector<std::string> estimated; // names of jobs without a recorded time
        double sum = 0;
        for (const auto& j : g.jobs)
        {
            sum += j.estimate;
            if (j.has_history)
            {
                recorded.push_back(&j);
            }
            else
            {
                estimated.push_back(short_name(j));
            }
        }
        if (recorded.empty())
        {
            c.println("no timing data for profile '" + profile_ + "' yet, build first");
            return;
        }
        std::sort(recorded.begin(), recorded.end(),
                  [](const Job* a, const Job* b) { return a->estimate > b->estimate; });

        std::string s =
            c.bold("Job times and peak memory") + c.dim(" (" + profile_ + ", the most recent run of each job)") + "\n";
        const double max = std::max(recorded[0]->estimate, 1e-9);
        for (const Job* j : recorded)
        {
            s += strprintf("%9s %5.1f%% %8s ", format_duration(j->estimate).c_str(),
                           100.0 * j->estimate / std::max(sum, 1e-9),
                           j->memory ? format_memory(j->memory).c_str() : "") +
                 c.cyan(bar_text(j->estimate / max, 30, " ")) + " " + j->display + "\n";
        }

        const CriticalPath critical = critical_path(g);
        // Best case: the build simulated with 1..N threads, never more threads than jobs.
        const int job_count = static_cast<int>(g.jobs.size());
        const int cores = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
        const int max_threads = std::min(jobs_option > 0 ? jobs_option : cores, job_count);
        const double fastest = simulate_full_build(g, max_threads, critical.chain).seconds;
        int useful = 1;
        while (useful < max_threads && simulate_full_build(g, useful, critical.chain).seconds > fastest * 1.01)
        {
            ++useful;
        }

        auto row = [&](const char* label, double seconds, const std::string& how) {
            s += c.bold(strprintf("%-16s %9s  ", label, format_duration(seconds).c_str())) + c.dim(how) + "\n";
        };
        auto note = [&](const std::string& text) { s += std::string(28, ' ') + c.dim(text) + "\n"; };

        s += "\n";
        row("sum of job times", sum,
            "all " + std::to_string(job_count) + " jobs one after another, what a build with -j1 takes");
        if (!estimated.empty())
        {
            const std::string count = std::to_string(estimated.size());
            if (estimated.size() > 4)
            {
                estimated.resize(4);
                estimated.push_back("...");
            }
            note(count + " jobs have no recorded time yet and are estimated from their file size (" +
                 join(estimated, ", ") + ")");
        }
        if (const auto& r = cache.last_full_build)
        {
            row("last full build", r->wall,
                strprintf("wall clock, %d jobs on %s, %.1fx parallel", r->jobs_run,
                          quantity(r->threads, "thread").c_str(), r->cpu / std::max(r->wall, 1e-9)));
        }
        if (const auto& r = cache.last_build;
            r && (!cache.last_full_build || r->jobs_run != r->jobs_total || r->jobs_total != job_count))
        {
            row("last build", r->wall,
                strprintf("wall clock, %d of %d jobs on %s", r->jobs_run, r->jobs_total,
                          quantity(r->threads, "thread").c_str()));
        }
        row("critical path", critical.seconds,
            join(critical.names, " → ") + ", these depend on each other and run in sequence");
        row("best case", fastest,
            "with -j" + std::to_string(useful) + ", simulated from the job times and their dependencies");
        if (fastest <= critical.seconds * 1.01)
        {
            note("reaches the critical path, more threads can't make it faster");
        }
        else if (useful < max_threads)
        {
            note("more threads don't help, the dependencies don't allow more jobs to run at the same time");
        }
        else if (max_threads == job_count)
        {
            note("every job gets its own thread");
        }
        else
        {
            note("limited by " + quantity(max_threads, "thread") + (jobs_option > 0 ? " (-j)" : " (cores)") +
                 ", more would still help");
        }
        if (const uint64_t memory = simulate_full_build(g, max_threads, critical.chain).memory)
        {
            s += c.bold(strprintf("%-16s %9s  ", "peak memory", format_memory(memory).c_str())) +
                 c.dim("with -j" + std::to_string(max_threads) + ", if the jobs of that build peak at the same time") +
                 "\n";
        }
        c.print(s);
    }

  private:
    std::string program_;
    std::string profile_;
    bool verbose_;

    // Longest chain of jobs that depend on each other (compile -> archive -> link):
    // no build can be faster than this, however many threads it uses.
    struct CriticalPath
    {
        double seconds = 0;
        std::vector<std::string> names;
        std::vector<double> chain; // per job: its time and that of the longest chain after it
    };

    static CriticalPath critical_path(const JobGraph& g)
    {
        CriticalPath result;
        result.chain.resize(g.jobs.size());
        std::vector<int> next(g.jobs.size(), -1);
        int first = 0;
        for (int i = static_cast<int>(g.jobs.size()) - 1; i >= 0; --i)
        {
            const double own = g.jobs[i].estimate;
            result.chain[i] = own;
            for (int d : g.jobs[i].dependents)
            {
                if (own + result.chain[d] > result.chain[i])
                {
                    result.chain[i] = own + result.chain[d];
                    next[i] = d;
                }
            }
            if (result.chain[i] >= result.seconds)
            {
                result.seconds = result.chain[i];
                first = i;
            }
        }
        for (int i = first; i >= 0; i = next[i])
        {
            result.names.push_back(short_name(g.jobs[i]));
        }
        return result;
    }

    // One file's diagnostics: a header line with the counts, then the compiler output.
    std::string diagnostic_block(const std::string& display, std::string text, int errors, int warnings,
                                 const std::string& command) const
    {
        auto& c = console();
        const std::string counts = counts_text(errors, warnings);
        const std::string title = "── " + display + " ";
        const int rule = std::min(c.width(), 100) - static_cast<int>(title.size() + strip_ansi(counts).size()) - 2;
        std::string block = "\n" + (errors ? c.red(title) : c.yellow(title)) +
                            c.dim(bar_text(0, std::max(rule, 3), "─")) + " " + counts + "\n";
        if (!command.empty())
        {
            block += c.dim("$ " + command) + "\n";
        }
        if (!c.color())
        {
            text = strip_ansi(text); // replayed output may have been captured in color
        }
        text.erase(text.find_last_not_of("\r\n") + 1);
        if (!text.empty())
        {
            block += text + "\n";
        }
        return block;
    }

    struct Simulation
    {
        double seconds = 0;
        uint64_t memory = 0; // the most that jobs running at the same time need
    };

    // A full build with `parallel` jobs, scheduled like the Executor does (longest remaining
    // chain first) without a memory limit, using the recorded durations and memory.
    static Simulation simulate_full_build(const JobGraph& g, int parallel, const std::vector<double>& priority)
    {
        const int n = static_cast<int>(g.jobs.size());
        std::vector<int> pending(n);
        auto by_priority = [&](int a, int b) { return priority[a] < priority[b]; };
        std::priority_queue<int, std::vector<int>, decltype(by_priority)> ready(by_priority);
        for (int i = 0; i < n; ++i)
        {
            pending[i] = static_cast<int>(g.jobs[i].deps.size());
            if (pending[i] == 0)
            {
                ready.push(i);
            }
        }
        using Running = std::pair<double, int>; // finish time, job
        std::priority_queue<Running, std::vector<Running>, std::greater<Running>> running;
        double now = 0;
        uint64_t memory = 0, peak = 0;
        while (!ready.empty() || !running.empty())
        {
            while (static_cast<int>(running.size()) < parallel && !ready.empty())
            {
                int id = ready.top();
                ready.pop();
                running.emplace(now + g.jobs[id].estimate, id);
                memory += g.jobs[id].memory;
            }
            peak = std::max(peak, memory);
            auto [finish, id] = running.top();
            running.pop();
            memory -= g.jobs[id].memory;
            now = finish;
            for (int d : g.jobs[id].dependents)
            {
                if (--pending[d] == 0)
                {
                    ready.push(d);
                }
            }
        }
        return {now, peak};
    }
};

// compile_commands.json for clangd, only rewritten when it changes.
inline void write_compdb(const JobGraph& g)
{
    const std::string cwd = json_escape(fs::current_path().generic_string());
    std::string json = "[\n";
    auto add = [&](const std::vector<std::string>& args, const std::string& file, const std::string& output) {
        json += json.size() > 2 ? ",\n" : "";
        json += "  {\n    \"directory\": \"" + cwd + "\",\n";
        json += "    \"file\": \"" + json_escape(fs::absolute(file).generic_string()) + "\",\n";
        if (!output.empty())
        {
            json += "    \"output\": \"" + json_escape(output) + "\",\n";
        }
        json += "    \"arguments\": [";
        const char* separator = "\"";
        for (const auto& arg : args)
        {
            json += separator + json_escape(arg) + "\"";
            separator = ", \"";
        }
        json += "]\n  }";
    };
    for (const auto& j : g.jobs)
    {
        if (j.type == JobType::Compile)
        {
            add(j.args, j.source, j.output);
        }
    }
    if (!self_source_path().empty())
    {
        add(self_compile_command(self_source_path(), "nobcpp"), self_source_path(), "");
    }
    json += "\n]\n";

    // only touch the file when it changed, clangd re-indexes on every write
    if (read_file("compile_commands.json") != json)
    {
        std::ofstream("compile_commands.json", std::ios::binary) << json;
    }
}

// ----------------------------------------------------------------------------------
// Dependencies: fetch(), cmake(), pkg_config()
// ----------------------------------------------------------------------------------

// The CMake build type that matches the active profiles.
inline std::string cmake_build_type(const Flags& profile)
{
    bool debug_info = profile.debug_info.value_or(false);
    switch (profile.opt.value_or(Opt::O0))
    {
    case Opt::O2:
    case Opt::O3:
        return debug_info ? "RelWithDebInfo" : "Release";
    case Opt::Os:
        return "MinSizeRel";
    default:
        return "Debug";
    }
}

// Fetched sources, the lockfile, CMake, nobcpp and pkg-config dependencies. Declared
inline std::string pkg_config_command()
{
    const std::string command = env_var("PKG_CONFIG");
    return command.empty() ? "pkg-config" : command;
}

// while the build script runs, resolved lazily: only what a command needs is downloaded,
// built or asked for. All fetched sources and build artifacts live out-of-source under
// `<build_dir>/_deps/`.
class Dependencies
{
  public:
    struct PrepareSettings
    {
        const Toolchain& toolchain;
        int jobs = 0;                      // 0: number of cores
        fs::path deps_dir;                 // build/_deps
        std::string build_type;            // for cmake() dependencies without their own
        std::vector<std::string> profiles; // active profiles (forwarded to nobcpp() deps)
    };
    Dependencies(Targets& targets, bool offline, bool verbose, std::function<fs::path()> src_dir_fn)
        : targets_(targets), offline_(offline), verbose_(verbose), src_dir_fn_(std::move(src_dir_fn))
    {
    }

    // -- declaring them, called by the build script -------------------------------------

    std::shared_ptr<Fetched> fetch(const std::string& name, const Source& source)
    {
        if (source.git.empty() == source.url.empty())
        {
            console().error("fetch(\"" + name + "\"): give either .git or .url");
            std::exit(1);
        }
        auto dep = std::make_shared<Fetched>(name, source, [this](Fetched& f) { resolve_fetched(f, false); });
        fetched_deps_.push_back(dep);
        fetched_names_.insert(name);
        return dep;
    }

    std::shared_ptr<Target> cmake(std::shared_ptr<Fetched> source, const CMakeOptions& options)
    {
        if (options.targets.empty())
        {
            console().error("cmake(" + source->name() +
                            "): name the CMake targets to link, e.g. .targets = {\"SDL3::SDL3\"}");
            std::exit(1);
        }
        if (options.package.empty() && options.targets[0].find("::") == std::string::npos)
        {
            console().error("cmake(" + source->name() + "): can't guess the find_package() name from '" +
                            options.targets[0] + "', set .package (e.g. .package = \"SFML\")");
            std::exit(1);
        }
        CMakeDep& dep = cmake_deps_.emplace_back();
        dep.target = add_target(source->name(), declared_origin("cmake", source->source()));
        dep.source = std::move(source);
        dep.options = options;
        return dep.target;
    }

    std::shared_ptr<Target> nobcpp(std::shared_ptr<Fetched> source, const NobCppOptions& options)
    {
        NobCppDep& dep = nobcpp_deps_.emplace_back();
        dep.target = add_target(options.name.empty() ? source->name() : options.name,
                                declared_origin("nobcpp", source->source()));
        dep.source = std::move(source);
        dep.options = options;
        return dep.target;
    }

    std::shared_ptr<Target> nobcpp(const fs::path& dir, const NobCppOptions& options)
    {
        const fs::path norm = dir.lexically_normal();
        std::string name = options.name;
        if (name.empty())
        {
            const fs::path absolute = absolute_path(norm); // ".." has a name too
            name = (absolute.has_filename() ? absolute : absolute.parent_path()).filename().string();
        }
        NobCppDep& dep = nobcpp_deps_.emplace_back();
        dep.target = add_target(name, "nobcpp, " + display_path(norm));
        dep.local_dir = norm;
        dep.options = options;
        return dep.target;
    }

    std::shared_ptr<Target> pkg_config(const std::string& package, bool static_libs)
    {
        PkgConfigDep& dep = pkg_config_deps_.emplace_back();
        dep.target = add_target(package, "pkg-config");
        dep.package = package;
        dep.static_libs = static_libs;
        return dep.target;
    }

    // -- resolving them -----------------------------------------------------------------

    // `roots` and everything they need, all targets if `roots` is empty.
    std::set<const Target*> needed(const std::vector<std::shared_ptr<Target>>& roots)
    {
        std::set<const Target*> reached;
        std::function<void(const std::vector<std::shared_ptr<Target>>&)> visit = [&](const auto& targets) {
            for (const auto& t : targets)
            {
                if (!reached.insert(t.get()).second)
                {
                    continue;
                }
                visit(t->deps());
                if (const CMakeDep* dep = find_cmake(t))
                {
                    visit(dep->options.depends);
                }
            }
        };
        visit(roots.empty() ? targets_.all() : roots);
        return reached;
    }

    // Resolves fetched sources, pkg-config packages, nobcpp() and cmake() dependencies
    // that the `roots` need (independent CMake builds run in parallel).
    bool prepare(const std::vector<std::shared_ptr<Target>>& roots, const PrepareSettings& settings)
    {
        const std::set<const Target*> needed_targets = needed(roots);
        auto is_needed = [&](const std::shared_ptr<Target>& t) { return needed_targets.contains(t.get()); };

        for (const auto& t : targets_.all())
        {
            if (is_needed(t))
            {
                for (const auto& dp : t->deferred_paths())
                {
                    resolve_fetched(*dp.path.fetched(), false);
                }
                t->resolve_deferred_paths();
            }
        }
        for (NobCppDep& d : nobcpp_deps_)
        {
            if (!is_needed(d.target) || d.prepared)
            {
                continue;
            }
            if (d.source)
            {
                resolve_fetched(*d.source, false);
                d.target->origin = "nobcpp, " + version_label(*d.source);
            }
            d.prepared = build_nobcpp_dep(d, settings);
            if (!d.prepared)
            {
                return false;
            }
        }
        std::vector<CMakeDep*> cmake_deps;
        for (CMakeDep& d : cmake_deps_)
        {
            if (is_needed(d.target) && !d.prepared)
            {
                resolve_fetched(*d.source, false);
                d.target->origin = "cmake, " + version_label(*d.source);
                cmake_deps.push_back(&d);
            }
        }
        for (PkgConfigDep& d : pkg_config_deps_)
        {
            if (is_needed(d.target) && !d.resolved)
            {
                d.resolved = resolve_pkg_config(d, settings.toolchain);
                if (!d.resolved)
                {
                    return false;
                }
            }
        }
        return cmake_deps.empty() || build_cmake_deps(cmake_deps, settings);
    }

    // Without network or builds: what the lockfile and build/_deps/src already have
    // (for 'stats').
    void resolve_cached_only()
    {
        for (const auto& f : fetched_deps_)
        {
            const std::string version = f->resolved() ? "" : known_version(*f);
            if (!version.empty() && fs::exists(source_dir(*f, version)))
            {
                f->set_resolved(version, source_dir(*f, version));
            }
        }
        for (const auto& t : targets_.all())
        {
            const auto& paths = t->deferred_paths();
            if (std::all_of(paths.begin(), paths.end(), [](const auto& dp) { return dp.path.fetched()->resolved(); }))
            {
                t->resolve_deferred_paths();
            }
        }
    }

    // Moves tags and branches of fetched dependencies to their latest commit. A full
    // update also drops lockfile entries of dependencies the build script doesn't fetch
    // anymore (only then: a dependency fetched conditionally, e.g. only if Python is
    // installed, must keep its pin during normal builds on other machines).
    void update(const std::vector<std::string>& names)
    {
        auto& c = console();
        std::set<const Fetched*> updated;
        for (const auto& f : fetched_deps_)
        {
            if (names.empty() || contains(names, f->name()))
            {
                resolve_fetched(*f, true);
                updated.insert(f.get());
            }
        }
        for (CMakeDep& d : cmake_deps_)
        {
            if (updated.contains(d.source.get()))
            {
                d.prepared = false;
                d.state = CMakeDep::State::Waiting;
                d.built = false;
            }
        }
        for (NobCppDep& d : nobcpp_deps_)
        {
            if (d.source && updated.contains(d.source.get()))
            {
                d.prepared = false;
            }
        }
        if (names.empty() && fs::exists("nobcpp.lock"))
        {
            std::erase_if(lockfile().entries, [&](const auto& entry) {
                if (is_fetched(entry.first))
                {
                    return false;
                }
                c.println(c.cyan("nobcpp.lock: ") + "removed " + entry.first + c.dim(" (not fetched anymore)"));
                return true;
            });
            lockfile().save();
        }
        c.println(c.green("✓ ") + (names.empty() ? "all fetched dependencies" : join(names, ", ")) +
                  " at the latest commit of their tag or branch (nobcpp.lock)");
    }

    // -- asking about them --------------------------------------------------------------

    bool is_fetched(const std::string& name) const
    {
        return fetched_names_.contains(name);
    }

    std::vector<std::string> fetched_names() const
    {
        return {fetched_names_.begin(), fetched_names_.end()};
    }

    // Source roots of local nobcpp() dependencies so header edits inside them recompile
    // dependents automatically.
    std::vector<std::string> tracked_roots() const
    {
        std::vector<std::string> out;
        for (const NobCppDep& d : nobcpp_deps_)
        {
            if (!d.local_dir.empty())
            {
                std::string root = str_lower_if_windows(absolute_path(d.local_dir / d.options.source_subdir));
                out.push_back(root.ends_with('/') ? root : root + "/");
            }
        }
        return out;
    }

  private:
    struct PkgConfigDep
    {
        std::shared_ptr<Target> target;
        std::string package;
        bool static_libs = false;
        bool resolved = false;
    };

    struct NobCppDep
    {
        std::shared_ptr<Target> target;
        std::shared_ptr<Fetched> source; // non-null for fetched git/archive deps
        fs::path local_dir;              // non-empty for local path deps
        NobCppOptions options;
        bool prepared = false;
    };

    struct CMakeDep
    {
        std::shared_ptr<Target> target;
        std::shared_ptr<Fetched> source;
        CMakeOptions options;
        // decided by plan_cmake_dep()
        std::vector<CMakeDep*> depends;
        std::string build_type;
        std::vector<std::string> common; // generator and compiler settings
        std::vector<std::string> configure;
        std::string prefix_path;
        fs::path dir, build_dir, install_dir, probe_dir, import_file, log_file;
        // progress, guarded by cmake_mutex_
        enum class State
        {
            Waiting,
            Running,
            Done,
            Failed
        } state = State::Waiting;
        bool prepared = false;
        bool built = false; // false: everything was there from an earlier run
        std::string phase;
        SteadyClock::time_point phase_start;
        double seconds = 0;
        std::string error;

        bool finished() const
        {
            return state == State::Done || state == State::Failed;
        }
    };

    Targets& targets_;
    bool offline_;
    bool verbose_;
    std::function<fs::path()> src_dir_fn_;
    std::vector<std::shared_ptr<Fetched>> fetched_deps_;
    std::set<std::string> fetched_names_;
    std::unique_ptr<Lockfile> lockfile_; // see lockfile()
    // lists: their elements stay in place, the dependencies point to each other
    std::list<PkgConfigDep> pkg_config_deps_;
    std::list<NobCppDep> nobcpp_deps_;
    std::list<CMakeDep> cmake_deps_;
    std::mutex cmake_mutex_;
    std::condition_variable cmake_changed_;

    // Dependencies are targets that only carry flags.
    std::shared_ptr<Target> add_target(const std::string& name, const std::string& origin)
    {
        auto target = targets_.add(name, Kind::HeaderOnly);
        target->origin = origin;
        return target;
    }

    CMakeDep* find_cmake(const std::shared_ptr<Target>& target)
    {
        auto it =
            std::find_if(cmake_deps_.begin(), cmake_deps_.end(), [&](const CMakeDep& d) { return d.target == target; });
        return it == cmake_deps_.end() ? nullptr : &*it;
    }

    // -- fetched sources ----------------------------------------------------------------

    // "cmake, v1.2.3": what is known before the dependency is resolved
    static std::string declared_origin(const std::string& kind, const Source& s)
    {
        const std::string label = !s.ref.empty() ? s.ref : !s.commit.empty() ? s.commit.substr(0, 12) : s.url;
        return kind + (label.empty() ? "" : ", " + label);
    }

    // "v1.2.3 0123456789ab" or the url of an archive
    static std::string version_label(const Source& s, const std::string& version)
    {
        return s.url.empty() ? (s.ref.empty() ? "" : s.ref + " ") + version.substr(0, 12) : s.url;
    }

    static std::string version_label(Fetched& f)
    {
        return version_label(f.source(), f.version());
    }

    fs::path source_dir(const Fetched& f, const std::string& version) const
    {
        return src_dir_fn_() / (f.name() + "-" + version.substr(0, 12) + (f.source().submodules ? "-sm" : ""));
    }

    // Read when it is needed for the first time.
    Lockfile& lockfile()
    {
        if (!lockfile_)
        {
            lockfile_ = std::make_unique<Lockfile>("nobcpp.lock");
        }
        return *lockfile_;
    }

    // The lockfile entry, unless the build script asks for something else by now.
    const Lockfile::Entry* locked_entry(const Fetched& f)
    {
        const Source& s = f.source();
        auto it = lockfile().entries.find(f.name());
        const bool usable =
            it != lockfile().entries.end() && it->second.url == s.git && (s.ref.empty() || it->second.ref == s.ref);
        return usable ? &it->second : nullptr;
    }

    // The version if it is known without network, else empty.
    std::string known_version(const Fetched& f)
    {
        const Source& s = f.source();
        if (!s.url.empty())
        {
            return hex64(hash_args({s.url}));
        }
        if (!s.commit.empty())
        {
            return s.commit;
        }
        const Lockfile::Entry* locked = locked_entry(f);
        return locked ? locked->commit : "";
    }

    // Asks the git server for the commit of a tag or branch and puts it in the lockfile.
    std::string look_up_commit(const Fetched& f)
    {
        auto& c = console();
        const std::string ref = f.source().ref.empty() ? "HEAD" : f.source().ref;
        if (offline_)
        {
            c.error("'" + f.name() + "' is not in nobcpp.lock yet, '" + ref + "' can't be looked up with --offline");
            std::exit(1);
        }
        const auto resolved = resolve_git_ref(f.source().git, ref);
        if (!resolved)
        {
            std::exit(1);
        }
        const Lockfile::Entry* locked = locked_entry(f);
        if (!locked || locked->commit != resolved->commit || locked->ref != resolved->ref)
        {
            c.println(c.cyan("nobcpp.lock: ") + f.name() + " " + resolved->ref + " → " +
                      resolved->commit.substr(0, 12) +
                      c.dim(locked ? " (was " + locked->commit.substr(0, 12) + ")" : ""));
            lockfile().entries[f.name()] = {f.source().git, resolved->ref, resolved->commit};
            lockfile().save();
        }
        return resolved->commit;
    }

    // Decides the version and downloads it if build/_deps/src doesn't have it yet.
    void resolve_fetched(Fetched& f, bool force_update)
    {
        if (f.resolved() && !force_update)
        {
            return;
        }
        auto& c = console();
        const Source& source = f.source();
        set_env("GIT_TERMINAL_PROMPT", "0"); // fail instead of hanging on a password prompt

        const bool pinned = !source.url.empty() || !source.commit.empty(); // by the build script
        std::string version = pinned || !force_update ? known_version(f) : "";
        if (version.empty())
        {
            version = look_up_commit(f);
        }
        const std::string label = version_label(source, version);
        const fs::path dir = source_dir(f, version);
        if (!fs::exists(dir))
        {
            if (offline_)
            {
                c.error("'" + f.name() + "' (" + label + ") is not downloaded yet and --offline is set");
                std::exit(1);
            }
            c.println(c.cyan("fetching ") + f.name() + " " + c.dim(label));
            const auto start = SteadyClock::now();
            if (!(source.url.empty() ? fetch_git(source.git, version, source.submodules, dir)
                                     : fetch_archive(source.url, dir)))
            {
                c.error("fetching '" + f.name() + "' failed");
                std::exit(1);
            }
            c.println(c.green("✓ ") + "fetched " + f.name() +
                      c.dim(" in " + format_duration(seconds_since(start)) + " → " + display_path(dir)));
        }
        f.set_resolved(version, dir);
    }

    // -- pkg-config ---------------------------------------------------------------------

    static bool resolve_pkg_config(PkgConfigDep& dep, const Toolchain& tc)
    {
        if (tc.msvc_like())
        {
            console().error("pkg_config(\"" + dep.package +
                            "\") needs a gcc or clang style compiler, use cmake() with msvc");
            return false;
        }
        const std::string exe = pkg_config_command();
        // --cflags and --libs separately: what a flag is for depends on where it came from
        auto query = [&](const char* what) -> std::optional<std::vector<std::string>> {
            std::vector<std::string> cmd = {exe, what};
            if (dep.static_libs)
            {
                cmd.push_back("--static");
            }
            cmd.push_back(dep.package);
            auto output = run_or_explain(cmd, "pkg-config " + dep.package);
            return output ? std::optional(split_args(*output)) : std::nullopt;
        };
        const auto cflags = query("--cflags");
        const auto libs = cflags ? query("--libs") : std::nullopt;
        if (!libs)
        {
            return false;
        }
        std::string version = run_capture({exe, "--modversion", dep.package}).output;
        version = version.substr(0, version.find_first_of("\r\n"));
        dep.target->origin = "pkg-config" + (version.empty() ? "" : ", " + version);

        // The value of the flag at args[i]: "-Ipath" or "-I path"
        auto value = [](const std::vector<std::string>& args, size_t& i, size_t prefix) {
            const std::string& a = args[i];
            return a.size() > prefix ? a.substr(prefix) : (i + 1 < args.size() ? args[++i] : std::string());
        };
        Flags& f = dep.target->public_flags;
        for (size_t i = 0; i < cflags->size(); ++i)
        {
            const std::string& a = (*cflags)[i];
            if (a.starts_with("-I"))
            {
                f.system_include_dirs.push_back(value(*cflags, i, 2)); // third party: no warnings
            }
            else if (a == "-isystem")
            {
                f.system_include_dirs.push_back(value(*cflags, i, 8));
            }
            else if (a.starts_with("-D"))
            {
                f.defines.push_back(value(*cflags, i, 2));
            }
            else
            {
                f.compile_flags.push_back(a); // -fopenmp, -pthread: the link gets them too
            }
        }
        for (size_t i = 0; i < libs->size(); ++i)
        {
            const std::string& a = (*libs)[i];
            const bool separate = a == "-L" || a == "-l"; // "-l m" -> "-lm"
            f.link_flags.push_back(separate ? a + value(*libs, i, 2) : a);
        }
        return true;
    }

    // -- building cmake() and nobcpp() dependencies -------------------------------------

    static void apply_import(Target& target, const ImportedFlags& imported)
    {
        Flags& f = target.public_flags;
        append(f.system_include_dirs, imported.includes); // third party: no warnings
        append(f.defines, imported.defines);
        append(f.compile_flags, imported.compile);
        std::copy_if(imported.link.begin(), imported.link.end(), std::back_inserter(f.link_flags),
                     [](const std::string& flag) { return !probe_link_flag(flag); });
    }

    // Part of the directory names, so changed settings never reuse a wrong build.
    static std::string short_hash(const std::vector<std::string>& args)
    {
        return hex64(hash_args(args)).substr(0, 10);
    }

    static ProcessResult run_logged(std::ofstream& log, const std::vector<std::string>& cmd, const fs::path& cwd = {})
    {
        log << "$ " << join(cmd, " ") << "\n";
        ProcessResult r = run_capture(cmd, cwd);
        log << r.output << "\n" << std::flush;
        return r;
    }

    static std::string failed_step(const std::string& what, const std::vector<std::string>& cmd, const ProcessResult& r,
                                   const fs::path& log_file)
    {
        auto& c = console();
        return what + " failed\n" + c.dim("$ " + join(cmd, " ")) + "\n" + tail_lines(r.output, 25) +
               c.dim("full log: " + display_path(log_file));
    }

    static void print_failure(const Target& target, const std::string& message)
    {
        console().print("\n" + console().red("── dependency " + target.name() + " ") + "\n" + message + "\n");
    }

    static void print_ready(const Target& target, const std::string& config, double seconds)
    {
        auto& c = console();
        c.println(c.green("✓ ") + target.name() +
                  c.dim(" (" + target.origin + ", " + config + ") ready in " + format_duration(seconds)));
    }

    // -- nobcpp() -----------------------------------------------------------------------

    // The profiles a nobcpp() dependency is built with: its own, else the active built-in
    // ones (it doesn't know the custom ones of this build script).
    static std::vector<std::string> forwarded_profiles(const NobCppOptions& o, const PrepareSettings& settings)
    {
        if (!o.profiles.empty())
        {
            return o.profiles;
        }
        std::vector<std::string> profiles;
        for (const auto& p : settings.profiles)
        {
            if (contains({"debug", "release", "relwithdebinfo", "asan", "tsan"}, p))
            {
                profiles.push_back(p);
            }
        }
        if (profiles.empty())
        {
            const std::string type = str_lower(settings.build_type);
            profiles.push_back(type == "debug" || type == "relwithdebinfo" ? type : "release");
        }
        return profiles;
    }

    // Compiles the build script of the dependency and runs its `export` command, which
    // builds it and writes the flags that its users need.
    bool build_nobcpp_dep(NobCppDep& d, const PrepareSettings& settings) const
    {
        auto& c = console();
        const NobCppOptions& o = d.options;
        const std::string& name = d.target->name();
        const fs::path src_root = absolute_path((d.source ? d.source->resolved_dir() : d.local_dir) / o.source_subdir);
        const fs::path script_path = src_root / o.script;
        std::error_code ec;
        if (!fs::is_regular_file(script_path, ec))
        {
            c.error("nobcpp(" + name + "): build script '" + display_path(script_path) + "' not found");
            return false;
        }

        const std::vector<std::string> profiles = forwarded_profiles(o, settings);
        const std::string cxx = settings.toolchain.full_cxx_spec();
        const std::string profile_str = join(profiles, "-");
        std::vector<std::string> key = {d.source ? d.source->version() : src_root.generic_string(),
                                        o.source_subdir,
                                        o.script,
                                        profile_str,
                                        cxx,
                                        settings.toolchain.version};
        append(key, o.options);
        append(key, o.targets);
        const fs::path dir = fs::absolute(settings.deps_dir) / (name + "-" + profile_str + "-" + short_hash(key));
        const fs::path import_file = dir / "import.txt";
        const fs::path log_file = dir / "nobcpp.log";
        const fs::path script_exe = dir / (target_windows ? "nobcpp_dep.exe" : "nobcpp_dep");

        // Fetched commits are immutable: reuse the cached export without invoking the child.
        if (d.source)
        {
            if (auto imported = ImportedFlags::load(import_file))
            {
                apply_import(*d.target, *imported);
                return true;
            }
        }

        fs::create_directories(dir, ec);
        const auto start = SteadyClock::now();
        std::ofstream log(log_file, std::ios::app);
        if (!fs::exists(script_exe, ec))
        {
            const auto cmd = self_compile_command(script_path.string(), script_exe.string());
            const ProcessResult r = run_logged(log, cmd, src_root);
            if (r.exit_code != 0)
            {
                print_failure(*d.target, failed_step("bootstrapping " + display_path(script_path), cmd, r, log_file));
                return false;
            }
        }

        std::vector<std::string> cmd = {
            script_exe.string(), "--no-color", "--build-dir", (dir / "build").string(), "--cxx", cxx, "-p",
            join(profiles, ",")};
        if (settings.jobs > 0)
        {
            append(cmd, {"-j", std::to_string(settings.jobs)});
        }
        if (offline_)
        {
            cmd.push_back("--offline");
        }
        append(cmd, o.options);
        append(cmd, {"export", import_file.string()});
        append(cmd, o.targets);
        const ProcessResult r = run_logged(log, cmd, src_root);
        if (r.exit_code != 0)
        {
            print_failure(*d.target, failed_step("nobcpp build", cmd, r, log_file));
            return false;
        }

        const auto imported = ImportedFlags::load(import_file);
        if (!imported)
        {
            c.error("nobcpp(" + name + "): export did not write " + display_path(import_file));
            return false;
        }
        apply_import(*d.target, *imported);
        if (d.source || r.output.find("everything up to date") == std::string::npos)
        {
            print_ready(*d.target, join(profiles, "+"), seconds_since(start));
        }
        return true;
    }

    // -- cmake() ------------------------------------------------------------------------

    // The CMake settings all dependencies are configured with: generator and compiler.
    static std::vector<std::string> common_cmake_settings(const Toolchain& tc)
    {
        std::vector<std::string> common;
        if (run_capture({"ninja", "--version"}).exit_code == 0)
        {
            append(common, {"-G", "Ninja"});
        }
        const std::string& cxx = tc.cxx.back();
        common.push_back("-DCMAKE_CXX_COMPILER=" + cxx);
        common.push_back("-DCMAKE_C_COMPILER=" + c_compiler_for(cxx));
        if (tc.cxx.size() > 1)
        {
            const std::string launcher = join({tc.cxx.begin(), tc.cxx.end() - 1}, ";");
            common.push_back("-DCMAKE_CXX_COMPILER_LAUNCHER=" + launcher);
            common.push_back("-DCMAKE_C_COMPILER_LAUNCHER=" + launcher);
        }
        if (!tc.extra_flags.empty())
        {
            common.push_back("-DCMAKE_CXX_FLAGS_INIT=" + join(tc.extra_flags, " "));
        }
        if (tc.msvc_like())
        {
            // the static runtime (/MT), what cl uses by default, mixing them fails to link
            append(common, {"-DCMAKE_POLICY_DEFAULT_CMP0091=NEW", "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded"});
        }
        return common;
    }

    // Decides the directories and the configure command of a dependency.
    bool plan_cmake_dep(CMakeDep& d, const std::vector<std::string>& common, const PrepareSettings& settings)
    {
        const CMakeOptions& o = d.options;
        const std::string& name = d.target->name();
        d.build_type = o.build_type.empty() ? settings.build_type : o.build_type;
        d.common = common;
        d.depends.clear();
        std::vector<std::string> prefix;
        for (const auto& target : o.depends)
        {
            CMakeDep* dep = find_cmake(target);
            if (!dep || dep == &d || dep->install_dir.empty())
            {
                console().error("cmake(" + name + "): .depends must name cmake() targets declared before it");
                return false;
            }
            d.depends.push_back(dep);
            prefix.push_back(dep->install_dir.generic_string());
        }
        // everything that influences the build decides its directory, so changing an
        // option or the profile never reuses a wrong build
        std::vector<std::string> key = {d.source->version(), o.source_subdir, d.build_type};
        append(key, common);
        append(key, prefix);
        append(key, o.options);
        d.dir = fs::absolute(settings.deps_dir) / (name + "-" + str_lower(d.build_type) + "-" + short_hash(key));
        d.build_dir = d.dir / "build";
        d.install_dir = d.dir / "install";
        d.log_file = d.dir / "nobcpp.log";
        prefix.insert(prefix.begin(), d.install_dir.generic_string());
        d.prefix_path = join(prefix, ";");

        std::vector<std::string> probe_key = {std::to_string(hash_args(key)), o.package};
        append(probe_key, o.targets);
        append(probe_key, o.components);
        append(probe_key, o.probe_variables);
        const std::string probe_id = short_hash(probe_key);
        d.probe_dir = d.dir / ("probe-" + probe_id);
        d.import_file = d.dir / ("import-" + probe_id + ".txt");

        d.configure = {"cmake",
                       "-S",
                       (d.source->resolved_dir() / o.source_subdir).string(),
                       "-B",
                       d.build_dir.string(),
                       "-DCMAKE_BUILD_TYPE=" + d.build_type,
                       "-DCMAKE_INSTALL_PREFIX=" + d.install_dir.string(),
                       "-DCMAKE_PREFIX_PATH=" + d.prefix_path,
                       "-DBUILD_SHARED_LIBS=OFF",
                       "-DCMAKE_POSITION_INDEPENDENT_CODE=ON"};
        append(d.configure, common);
        for (const auto& opt : o.options)
        {
            d.configure.push_back("-D" + opt); // after the defaults, so they can be overridden
        }
        return true;
    }

    // Builds all of them at the same time, each on its own thread, and shows the progress.
    bool build_cmake_deps(const std::vector<CMakeDep*>& deps, const PrepareSettings& settings)
    {
        const std::vector<std::string> common = common_cmake_settings(settings.toolchain);
        for (CMakeDep* d : deps)
        {
            if (!plan_cmake_dep(*d, common, settings))
            {
                return false;
            }
        }
        const int cores = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
        const auto to_build =
            std::count_if(deps.begin(), deps.end(), [](const CMakeDep* d) { return !fs::exists(d->import_file); });
        const int jobs_per_dep =
            std::max(1, (settings.jobs > 0 ? settings.jobs : cores) / std::max(1, static_cast<int>(to_build)));

        const auto start = SteadyClock::now();
        std::vector<std::thread> threads;
        for (CMakeDep* d : deps)
        {
            threads.emplace_back([this, d, jobs_per_dep] { run_cmake_dep(*d, jobs_per_dep); });
        }
        {
            std::unique_lock<std::mutex> lock(cmake_mutex_);
            while (!std::all_of(deps.begin(), deps.end(), [](const CMakeDep* d) { return d->finished(); }))
            {
                show_cmake_progress(deps, start);
                cmake_changed_.wait_for(lock, std::chrono::milliseconds(150));
            }
        }
        for (auto& t : threads)
        {
            t.join();
        }
        auto& c = console();
        c.clear_status();

        bool ok = true;
        for (const CMakeDep* d : deps)
        {
            if (d->state == CMakeDep::State::Failed)
            {
                ok = false;
                print_failure(*d->target, d->error);
            }
            else if (d->built)
            {
                print_ready(*d->target, d->build_type, d->seconds);
            }
        }
        if (!ok)
        {
            c.println("\n" + c.red("✗ ") + "a dependency failed to build");
        }
        return ok;
    }

    // Called with cmake_mutex_ held.
    static void show_cmake_progress(const std::vector<CMakeDep*>& deps, SteadyClock::time_point start)
    {
        auto& c = console();
        std::vector<std::string> parts;
        for (const CMakeDep* d : deps)
        {
            if (d->state == CMakeDep::State::Running && d->built)
            {
                parts.push_back(c.cyan(d->target->name()) + " " + d->phase + " " +
                                c.dim(format_duration(seconds_since(d->phase_start))));
            }
        }
        if (c.tty() && !parts.empty())
        {
            c.set_status(c.dim("dependencies (" + format_duration(seconds_since(start)) + ")  ") +
                         join(parts, c.dim(" · ")));
        }
    }

    // What the thread of a dependency does: waits for those it needs, then builds it.
    void run_cmake_dep(CMakeDep& d, int jobs)
    {
        std::unique_lock<std::mutex> lock(cmake_mutex_);
        cmake_changed_.wait(lock, [&] {
            return std::all_of(d.depends.begin(), d.depends.end(), [](const CMakeDep* x) { return x->finished(); });
        });
        if (std::any_of(d.depends.begin(), d.depends.end(),
                        [](const CMakeDep* x) { return x->state == CMakeDep::State::Failed; }))
        {
            d.error = "not built because a dependency it needs failed";
            d.state = CMakeDep::State::Failed;
        }
        else
        {
            d.state = CMakeDep::State::Running;
            lock.unlock();
            const auto start = SteadyClock::now();
            const bool ok = build_cmake_dep(d, jobs);
            lock.lock();
            d.seconds = seconds_since(start);
            d.state = ok ? CMakeDep::State::Done : CMakeDep::State::Failed;
            d.prepared = ok;
        }
        cmake_changed_.notify_all();
    }

    // Configures, builds and installs a CMake dependency (unless an earlier run did), then
    // asks CMake which flags its targets need.
    bool build_cmake_dep(CMakeDep& d, int jobs)
    {
        if (auto imported = ImportedFlags::load(d.import_file))
        {
            apply_import(*d.target, *imported);
            return true;
        }
        std::error_code ec;
        fs::create_directories(d.dir, ec);
        std::ofstream log(d.log_file, std::ios::app);
        auto step = [&](const std::string& phase, const std::vector<std::string>& cmd) {
            {
                std::lock_guard<std::mutex> lock(cmake_mutex_);
                d.built = true;
                d.phase = phase;
                d.phase_start = SteadyClock::now();
            }
            auto& c = console();
            if (!c.tty() || verbose_)
            {
                c.println(c.dim("  " + d.target->name() + ": " + phase));
            }
            const ProcessResult r = run_logged(log, cmd);
            if (r.exit_code != 0)
            {
                d.error = failed_step("cmake " + phase, cmd, r, d.log_file);
            }
            return r.exit_code == 0;
        };

        const fs::path installed = d.dir / "installed";
        if (!fs::exists(installed))
        {
            const std::string build_dir = d.build_dir.string();
            if (!step("configure", d.configure) ||
                !step("build",
                      {"cmake", "--build", build_dir, "--config", d.build_type, "--parallel", std::to_string(jobs)}) ||
                !step("install", {"cmake", "--install", build_dir, "--config", d.build_type}))
            {
                return false;
            }
            std::ofstream(installed) << "ok\n";
        }

        const fs::path probe_build = write_cmake_probe(d);
        std::vector<std::string> probe = {"cmake",
                                          "-S",
                                          d.probe_dir.string(),
                                          "-B",
                                          probe_build.string(),
                                          "-DCMAKE_BUILD_TYPE=" + d.build_type,
                                          "-DCMAKE_PREFIX_PATH=" + d.prefix_path};
        append(probe, d.common);
        // without this the probe would report the default flags of its build type
        for (const std::string var : {"CMAKE_C_FLAGS", "CMAKE_CXX_FLAGS", "CMAKE_EXE_LINKER_FLAGS"})
        {
            for (const char* config : {"", "_DEBUG", "_RELEASE", "_RELWITHDEBINFO", "_MINSIZEREL"})
            {
                probe.push_back("-D" + var + config + "=");
            }
        }
        if (!step("import", probe))
        {
            return false;
        }
        std::string error;
        auto imported = ImportedFlags::from_file_api(probe_build, error);
        if (!imported)
        {
            d.error = "reading what CMake reported failed: " + error;
            return false;
        }
        imported->save(d.import_file);
        apply_import(*d.target, *imported);
        return true;
    }

    // A tiny project that links the requested targets: CMake resolves everything they
    // need (includes, defines, transitive libraries) and reports it via its file API.
    // Returns its build directory.
    static fs::path write_cmake_probe(const CMakeDep& d)
    {
        std::error_code ec;
        fs::remove_all(d.probe_dir, ec);
        const fs::path build_dir = d.probe_dir / "build";
        const fs::path query_dir = build_dir / ".cmake" / "api" / "v1" / "query";
        fs::create_directories(query_dir, ec);
        std::ofstream(query_dir / "codemodel-v2");
        std::ofstream(d.probe_dir / "probe.cpp") << "int main() { return 0; }\n";

        std::ofstream out(d.probe_dir / "CMakeLists.txt");
        out << "cmake_minimum_required(VERSION 3.16)\nproject(nobcpp_probe C CXX)\n";
        std::set<const CMakeDep*> found;
        std::function<void(const CMakeDep&, const char*)> find_package = [&](const CMakeDep& dep, const char* mode) {
            if (!found.insert(&dep).second)
            {
                return;
            }
            for (const CMakeDep* sub : dep.depends)
            {
                find_package(*sub, "QUIET");
            }
            const CMakeOptions& o = dep.options;
            for (const std::string& v : o.probe_variables)
            {
                const size_t eq = v.find('=');
                out << "set(" << v.substr(0, eq) << " \"" << (eq == std::string::npos ? "" : v.substr(eq + 1))
                    << "\")\n";
            }
            out << "find_package(" << (o.package.empty() ? o.targets[0].substr(0, o.targets[0].find("::")) : o.package)
                << " " << mode << (o.components.empty() ? "" : " COMPONENTS " + join(o.components, " ")) << ")\n";
        };
        find_package(d, "REQUIRED");
        out << "add_executable(nobcpp_probe probe.cpp)\n"
            << "target_link_libraries(nobcpp_probe PRIVATE " << join(d.options.targets, " ") << ")\n";
        return build_dir;
    }
};

// ----------------------------------------------------------------------------------
// Build: what the build script talks to
// ----------------------------------------------------------------------------------

class Scope;

// The API of a build script. It declares targets, profiles, options and dependencies;
// run() resolves the command line into commands and carries them out with the parts
// above: Dependencies -> Planner -> Executor -> record_build() -> Reporter.
class Build
{
  public:
    // Flags for every target. Profiles are applied on top.
    Flags flags;
    std::string build_dir = "build";
    // also put the default compiler into the build directory name (build/debug-c++);
    // a compiler chosen with --cxx always is
    bool compiler_in_build_dir = false;
    std::string default_profile = "debug";

    Build(int argc, char** argv)
        : cli_(argc, argv), deps_(targets_, cli_.options().offline, cli_.options().verbose,
                                  [this]() { return effective_build_dir() / "_deps" / "src"; })
    {
        console().configure(cli_.options().color);
    }

    // Registers (or replaces) a profile. Several profiles can be active at once and are
    // merged in command line order: `./nobcpp release asan` or `-p release,asan`.
    void profile(const std::string& name, const Profile& p)
    {
        profiles_.set(name, p);
    }

    // True if `name` was selected on the command line (or is the default profile).
    // Usable while defining targets, before run().
    bool profile_active(const std::string& name) const
    {
        return contains(selected_profiles(), name);
    }

    // The targets. `src_dir`: adds all sources below it, see Target::add_sources.
    std::shared_ptr<Target> executable(const std::string& name, const PathArg& src_dir = {})
    {
        return add_target({}, name, Kind::Executable, src_dir);
    }

    std::shared_ptr<Target> static_lib(const std::string& name, const PathArg& src_dir = {})
    {
        return add_target({}, name, Kind::StaticLib, src_dir);
    }

    std::shared_ptr<Target> shared_lib(const std::string& name, const PathArg& src_dir = {})
    {
        return add_target({}, name, Kind::SharedLib, src_dir);
    }

    // A header only library, e.g. third party code: linking it only adds its include
    // directory (and any public flags you give it). With `system` its warnings are hidden.
    std::shared_ptr<Target> header_lib(const std::string& name, const PathArg& include_dir = {}, bool system = false)
    {
        return add_header_lib({}, name, include_dir, system);
    }

    // A target that only runs commands (see Target::add_command), e.g. shaders.
    std::shared_ptr<Target> custom(const std::string& name)
    {
        return add_custom({}, name);
    }

    // Downloads sources out-of-source into `<build_dir>/_deps/src/` (once per commit) and
    // returns where they are. Tags and branches are pinned to a commit in nobcpp.lock,
    // './nobcpp update' moves them. Use the sources directly (header only libraries,
    // or compile them with static_lib()), build them with cmake(), or build them with
    // nobcpp().
    std::shared_ptr<Fetched> fetch(const std::string& name, const Source& source)
    {
        return deps_.fetch(name, source);
    }

    // Builds and installs a fetched CMake project into build/_deps (once per build
    // type and set of options), then imports `options.targets` with everything they
    // need: include directories (as system headers), defines and transitive libraries.
    std::shared_ptr<Target> cmake(std::shared_ptr<Fetched> source, const CMakeOptions& options)
    {
        return deps_.cmake(std::move(source), options);
    }

    // Builds another nobcpp project (fetched or local path) out-of-source inside
    // build/_deps and imports its targets (include directories, defines, libraries and
    // transitive link flags).
    std::shared_ptr<Target> nobcpp(std::shared_ptr<Fetched> source, const NobCppOptions& options = {})
    {
        return deps_.nobcpp(std::move(source), options);
    }

    std::shared_ptr<Target> nobcpp(const fs::path& dir, const NobCppOptions& options = {})
    {
        return deps_.nobcpp(dir, options);
    }

    // Imports a library installed on the system via pkg-config (gcc/clang only).
    std::shared_ptr<Target> pkg_config(const std::string& package, bool static_libs = false)
    {
        return deps_.pkg_config(package, static_libs);
    }

    // An option of the build script: --name=value or --name value. Returns the value
    // from the command line or `default_value`. Shown by 'help'. When `affects_build_dir`
    // is true, a non-default value gets its own build directory.
    std::string option(const std::string& name, const std::string& default_value, const std::string& help,
                       bool affects_build_dir = false)
    {
        return cli_.option(name, default_value, help, affects_build_dir);
    }

    // A switch of the build script: --name or --name=true / --no-name or --name=false.
    bool flag(const std::string& name, bool default_value, const std::string& help, bool affects_build_dir = false)
    {
        return cli_.flag(name, default_value, help, affects_build_dir);
    }

    // Picks the first working compiler from `candidates` as the default (ignored when
    // --cxx or $CXX was given). If `probe_source` is given, the candidate must also
    // compile (and link) it with the current b.flags.std. Resolved lazily on first use.
    void default_compiler(std::vector<std::string> candidates, std::string probe_source = {},
                          std::vector<std::string> probe_flags = {})
    {
        default_candidates_ = std::move(candidates);
        default_probe_source_ = std::move(probe_source);
        default_probe_flags_ = std::move(probe_flags);
    }

    // Whether the compiler accepts `source` with `flags` (and links it, unless `link` is
    // false), like CMake's check_cxx_source_compiles: e.g. does OpenMP work with this
    // clang. The language standard of b.flags applies. Results are cached in
    // build/probes (keyed by compiler, flags and source), asking again costs nothing.
    bool try_compile(const std::string& source, const std::vector<std::string>& extra_flags = {}, bool link = true)
    {
        return try_compile_with(toolchain(), source, extra_flags, link);
    }

    // Whether `#include <header>` compiles with the active compiler (cached in build/probes).
    bool has_header(const std::string& header, const std::vector<std::string>& extra_flags = {})
    {
        return try_compile("#include <" + header + ">\nint main() { return 0; }\n", extra_flags, false);
    }

    // Whether `package` is available via pkg-config (false on MSVC or if pkg-config is missing).
    bool has_pkg_config(const std::string& package)
    {
        if (toolchain().msvc_like())
        {
            return false;
        }
        const ProcessResult r = run_capture({pkg_config_command(), "--exists", package});
        return r.started && r.exit_code == 0;
    }

    // Targets of a project in another directory, see Scope.
    Scope scope(const fs::path& root);

    // Another compiler for source files with other extensions (CUDA, HIP, ...), see
    // Language. Register it before adding sources, add_sources() then picks them up.
    void add_language(const Language& language)
    {
        if (language.extensions.empty() || language.compiler.empty())
        {
            console().error("add_language(): needs .extensions and .compiler");
            std::exit(1);
        }
        for (const auto& ext : language.extensions)
        {
            source_extensions().insert(ext);
        }
        languages_.push_back(language);
    }

    // Where executables and libraries of the selected profiles end up, e.g. build/debug.
    fs::path output_dir() const
    {
        return effective_build_dir() / profile_dir_name(selected_profiles(), compiler_for_dir(), cli_.dir_tags());
    }

    // The compiler selected via --cxx, $CXX, Build::default_compiler() or the platform
    // default. Exits if it cannot be found.
    const Toolchain& toolchain()
    {
        if (!toolchain_)
        {
            const std::string& cxx = cli_.options().cxx;
            const bool pick = cxx.empty() && env_var("CXX").empty() && !default_candidates_.empty();
            toolchain_ = pick ? pick_default_compiler() : detect_toolchain(cxx.empty() ? nob::default_compiler() : cxx);
            if (!toolchain_)
            {
                std::exit(1);
            }
        }
        return *toolchain_;
    }

    // Executes the commands given on the command line. Returns the exit code for main.
    int run()
    {
        const std::vector<Action> actions = resolve_actions();
        const Session s = session();
        for (const auto& [cmd, args] : actions)
        {
            bool ok = true;
            if (cmd == "help")
            {
                print_help();
            }
            else if (cmd == "build")
            {
                ok = cmd_build(s, lookup_targets(args));
            }
            else if (cmd == "rebuild")
            {
                ok = cmd_rebuild(s, lookup_targets(args));
            }
            else if (cmd == "clean")
            {
                ok = cmd_clean(s, false);
            }
            else if (cmd == "cleanall")
            {
                ok = cmd_clean(s, true);
            }
            else if (cmd == "compdb")
            {
                ok = cmd_compdb(s);
            }
            else if (cmd == "stats")
            {
                cmd_stats(s);
            }
            else if (cmd == "tree")
            {
                cmd_tree(s);
            }
            else if (cmd == "warnings")
            {
                reporter(s).stored_warnings(load_cache(s), args);
            }
            else if (cmd == "update")
            {
                deps_.update(args);
            }
            else if (cmd == "export")
            {
                ok = cmd_export(s, args);
            }
            else if (cmd == "run")
            {
                return cmd_run(s, args.empty() ? "" : args[0]);
            }
            if (!ok)
            {
                return 1;
            }
        }
        return 0;
    }

  private:
    friend class Scope; // adds targets with another base directory

    // A command and the arguments that belong to it, e.g. the targets to build.
    struct Action
    {
        std::string command;
        std::vector<std::string> args;
    };

    // The selected profiles and where their outputs go, fixed when run() starts.
    struct Session
    {
        std::vector<std::string> profiles;
        Flags profile_flags;
        Layout layout;
    };

    CommandLine cli_;
    Profiles profiles_;
    Targets targets_;
    Dependencies deps_;
    std::vector<Language> languages_;
    std::optional<Toolchain> toolchain_; // see toolchain()
    std::vector<std::string> default_candidates_;
    std::string default_probe_source_;
    std::vector<std::string> default_probe_flags_;

    // -- adding targets; relative paths given to them are relative to `base` ------------

    std::shared_ptr<Target> add_target(const fs::path& base, const std::string& name, Kind kind,
                                       const PathArg& src_dir = {})
    {
        auto target = targets_.add(name, kind);
        target->base = base;
        if (!src_dir.empty())
        {
            target->add_sources(src_dir);
        }
        return target;
    }

    std::shared_ptr<Target> add_header_lib(const fs::path& base, const std::string& name, const PathArg& include_dir,
                                           bool system)
    {
        auto target = add_target(base, name, Kind::HeaderOnly);
        if (!include_dir.empty())
        {
            target->include_dir(include_dir, true, system);
        }
        return target;
    }

    std::shared_ptr<Target> add_custom(const fs::path& base, const std::string& name)
    {
        auto target = add_target(base, name, Kind::HeaderOnly);
        target->origin = "custom commands";
        return target;
    }

    // -- the compiler -------------------------------------------------------------------

    // The first candidate of Build::default_compiler() that works.
    std::optional<Toolchain> pick_default_compiler()
    {
        for (const auto& candidate : default_candidates_)
        {
            auto tc = detect_toolchain(candidate, /*quiet=*/true);
            if (tc && (default_probe_source_.empty() ||
                       try_compile_with(*tc, default_probe_source_, default_probe_flags_, true)))
            {
                return tc;
            }
        }
        console().error("none of the default compilers (" + join(default_candidates_, ", ") + ") worked");
        return std::nullopt;
    }

    bool try_compile_with(const Toolchain& tc, const std::string& source, const std::vector<std::string>& extra_flags,
                          bool link) const
    {
        std::vector<std::string> key = tc.base_command();
        append(key, {tc.version, link ? "link" : "compile", flags.std ? std::to_string(*flags.std) : "", source});
        append(key, extra_flags);
        const std::string id = hex64(hash_args(key));
        const fs::path dir = effective_build_dir() / "probes";
        const fs::path result_file = dir / (id + ".result");
        if (auto cached = read_file(result_file); cached && !cached->empty())
        {
            return (*cached)[0] == '1';
        }

        std::error_code ec;
        fs::create_directories(dir, ec);
        const std::string src = (dir / (id + ".cpp")).string();
        const std::string out = (dir / (id + (link ? (target_windows ? ".exe" : ".bin") : tc.obj_ext()))).string();
        std::ofstream(src, std::ios::trunc) << source;

        std::vector<std::string> cmd = tc.base_command();
        if (tc.msvc_like())
        {
            append(cmd, {"/nologo", "/EHsc"});
        }
        if (flags.std)
        {
            cmd.push_back(tc.std_flag(*flags.std));
        }
        append(cmd, extra_flags);
        if (!link)
        {
            cmd.push_back(tc.msvc_like() ? "/c" : "-c");
        }
        cmd.push_back(src);
        if (!tc.msvc_like())
        {
            append(cmd, {"-o", out});
        }
        else if (link)
        {
            append(cmd, {"/Fe" + out, "/Fo" + (dir / id).string() + ".obj"});
        }
        else
        {
            cmd.push_back("/Fo" + out);
        }
        const ProcessResult r = run_capture(cmd);
        const bool ok = r.started && r.exit_code == 0;
        const fs::path log_file = dir / (id + ".log");
        std::ofstream(log_file, std::ios::trunc) << "$ " << join(cmd, " ") << "\n" << r.output;
        std::ofstream(result_file, std::ios::trunc) << (ok ? "1" : "0") << "\n";
        fs::remove(out, ec);
        if (cli_.options().verbose)
        {
            console().println(
                console().dim("probe " + id + ": " + (ok ? "works" : "fails") + " (" + display_path(log_file) + ")"));
        }
        return ok;
    }

    // The compiler that is part of the build directory's name, empty if it isn't.
    std::string compiler_for_dir() const
    {
        if (!cli_.options().cxx.empty() || !compiler_in_build_dir)
        {
            return cli_.options().cxx;
        }
        return toolchain_ ? toolchain_->full_cxx_spec() : nob::default_compiler();
    }

    // -- what the commands need ---------------------------------------------------------

    fs::path effective_build_dir() const
    {
        return cli_.options().build_dir.empty() ? build_dir : cli_.options().build_dir;
    }

    std::vector<std::string> selected_profiles() const
    {
        return profiles_.selected(cli_.options(), default_profile);
    }

    Session session()
    {
        const std::vector<std::string> profiles = selected_profiles();
        return {profiles, profiles_.merged(profiles),
                Layout{output_dir(), [this]() -> const Toolchain& { return toolchain(); }, &targets_}};
    }

    Reporter reporter(const Session& s) const
    {
        return Reporter(cli_.program(), join(s.profiles, "+"), cli_.options().verbose);
    }

    static Cache load_cache(const Session& s)
    {
        Cache cache;
        cache.load(s.layout.cache_file());
        return cache;
    }

    bool prepare(const Session& s, const std::vector<std::shared_ptr<Target>>& roots)
    {
        return deps_.prepare(roots, {toolchain(), cli_.options().jobs, effective_build_dir() / "_deps",
                                     cmake_build_type(s.profile_flags), s.profiles});
    }

    JobGraph plan(const Session& s, const Cache& cache, const std::vector<std::shared_ptr<Target>>& roots)
    {
        return Planner({toolchain(), flags, s.profile_flags, s.layout, targets_, languages_, cache}).plan(roots);
    }

    std::vector<std::shared_ptr<Target>> lookup_targets(const std::vector<std::string>& names,
                                                        bool prefer_exe = true) const
    {
        std::vector<std::shared_ptr<Target>> found;
        for (const auto& name : names)
        {
            if (auto t = targets_.find(name, prefer_exe))
            {
                found.push_back(std::move(t));
            }
        }
        return found;
    }

    std::vector<std::shared_ptr<Target>> targets_where(const std::function<bool(const Target&)>& wanted) const
    {
        std::vector<std::shared_ptr<Target>> found;
        std::copy_if(targets_.all().begin(), targets_.all().end(), std::back_inserter(found),
                     [&](const auto& t) { return wanted(*t); });
        return found;
    }

    static std::vector<std::string> names_of(const std::vector<std::shared_ptr<Target>>& targets)
    {
        std::vector<std::string> names;
        for (const auto& t : targets)
        {
            names.push_back(t->name());
        }
        return names;
    }

    // -- the command line ---------------------------------------------------------------

    // Sorts the positional arguments into commands and their arguments.
    std::vector<Action> resolve_actions()
    {
        const Options& o = cli_.options();
        cli_.check_unclaimed();
        std::vector<Action> actions;
        for (const std::string& p : o.positionals)
        {
            if (p.empty())
            {
                continue; // the value of a build script option
            }
            if (is_command(p))
            {
                actions.push_back({p, {}});
            }
            else if (profiles_.contains(p))
            {
                continue; // see Profiles::selected()
            }
            else if (!actions.empty() && takes_argument(actions.back(), p))
            {
                actions.back().args.push_back(p);
            }
            else if (targets_.find(p))
            {
                actions.push_back({"build", {p}});
            }
            else
            {
                cli_.usage_error("unknown command, profile or target '" + p + "'");
            }
        }
        for (const auto& p : o.profiles)
        {
            if (!profiles_.contains(p))
            {
                cli_.usage_error("unknown profile '" + p + "' (available: " + join(profiles_.names(), ", ") + ")");
            }
        }
        if (!o.run_args.empty() &&
            std::none_of(actions.begin(), actions.end(), [](const Action& a) { return a.command == "run"; }))
        {
            cli_.usage_error("arguments after '--' are only used by 'run'");
        }
        if (actions.empty())
        {
            actions.push_back({"build", {}});
        }
        if (!profiles_.contains(default_profile))
        {
            cli_.usage_error("default profile '" + default_profile + "' does not exist");
        }
        return actions;
    }

    // Whether `arg` belongs to the command before it.
    bool takes_argument(const Action& action, const std::string& arg) const
    {
        const std::string& cmd = action.command;
        if (cmd == "update" && !deps_.is_fetched(arg))
        {
            cli_.usage_error("'" + arg +
                             "' is not a fetched dependency (fetched: " + join(deps_.fetched_names(), ", ") + ")");
        }
        if (cmd == "export" && !action.args.empty() && !targets_.find(arg)) // the first one is the output file
        {
            cli_.usage_error("unknown target '" + arg + "'");
        }
        return cmd == "update" || cmd == "export" || cmd == "warnings" ||
               ((cmd == "build" || cmd == "rebuild" || (cmd == "run" && action.args.empty())) && targets_.find(arg));
    }

    void print_help() const
    {
        auto& c = console();
        const std::string& program = cli_.program();
        std::string s = c.bold("usage: ") + program + " [commands...] [profiles...] [options] [-- run args]\n\n";
        s += c.bold("commands:\n");
        for (const auto& [name, help] : command_help())
        {
            s += strprintf("  %-10s %s\n", name.c_str(), help.c_str());
        }
        s += c.bold("\nprofiles:") + " (combine them: '" + program + " release asan', default: " + default_profile +
             ")\n  " + join(profiles_.names(), ", ") + "\n";
        s += c.bold("\noptions:\n");
        s += "  -p, --profile a,b  select profiles (same as naming them)\n";
        s += "  -j, --jobs N       parallel jobs (default: number of cores)\n";
        s += "      --max-ram SIZE start fewer jobs at once if they need more memory, e.g. 8G, or off\n";
        s += "                     (default: the RAM available when the build starts)\n";
        s += "  -v, --verbose      print every command\n";
        s += "      --fail-fast    stop starting new jobs after the first failure\n";
        s += "      --offline      never download, use already fetched sources in build/_deps/src\n";
        s += "      --cxx CMD      compiler to use (default: $CXX or " + nob::default_compiler() + ")\n";
        s += "      --build-dir D  override the build directory (default: " + build_dir + ")\n";
        s += "      --color WHEN   auto, always or never (also: --no-color, $NO_COLOR)\n";
        if (!cli_.script_options().empty())
        {
            s += c.bold("\nbuild script options:\n");
            for (const auto& o : cli_.script_options())
            {
                const std::string left = o.is_flag ? "--" + o.name + ", --no-" + o.name : "--" + o.name + " VALUE";
                s += strprintf("  %-22s %s", left.c_str(), o.help.c_str()) +
                     (o.is_flag || o.value.empty() ? "" : " (default: " + o.value + ")") + "\n";
            }
        }
        s += c.bold("\nexamples:\n");
        s += "  " + program + "                    debug build\n";
        s += "  " + program + " release run -- x   release build, run with argument x\n";
        s += "  " + program + " -p release,asan    release build with sanitizers\n";
        s += "  " + program + " --cxx clang++ -j8  build with clang using 8 jobs\n";
        c.print(s);
    }

    // -- the commands -------------------------------------------------------------------

    // Builds `roots` and what they need, everything if `roots` is empty.
    bool cmd_build(const Session& s, const std::vector<std::shared_ptr<Target>>& roots, bool update_compdb = true)
    {
        const Options& o = cli_.options();
        if (!prepare(s, roots))
        {
            return false;
        }
        const bool full_build = roots.empty();
        Cache cache = load_cache(s);
        JobGraph graph = plan(s, cache, roots);
        if (update_compdb && (full_build || !fs::exists("compile_commands.json")))
        {
            write_compdb(graph);
        }
        const Toolchain& tc = toolchain();
        if (o.verbose)
        {
            console().println(console().dim("compiler: " + tc.full_cxx_spec() + " (" + family_name(tc.family) + ", " +
                                            tc.version + ")"));
        }
        const Executor::Result result = Executor(graph, {tc, o.jobs, o.verbose, o.fail_fast, o.max_ram}).run();
        record_build(cache, graph, result, s.layout, full_build, deps_.tracked_roots());
        const Reporter report = reporter(s);
        report.diagnostics(graph);
        report.summary(graph, result);
        report.hidden_warnings(graph, cache);
        return result.ok;
    }

    bool cmd_rebuild(const Session& s, const std::vector<std::shared_ptr<Target>>& roots)
    {
        if (roots.empty())
        {
            return cmd_clean(s, false) && cmd_build(s, {});
        }
        // only the named targets: delete their outputs and forget that they are current
        if (!prepare(s, roots))
        {
            return false;
        }
        Cache cache = load_cache(s);
        std::error_code ec;
        for (const auto& j : plan(s, cache, roots).jobs)
        {
            fs::remove(j.output, ec);
            for (const auto& output : j.extra_outputs)
            {
                fs::remove(output, ec);
            }
            if (auto it = cache.entries.find(j.output); it != cache.entries.end())
            {
                it->second.mark_outdated();
            }
        }
        cache.save(s.layout.cache_file());
        return cmd_build(s, roots);
    }

    // Deletes the outputs of the selected profiles, or the whole build directory.
    bool cmd_clean(const Session& s, bool all) const
    {
        const fs::path dir = all ? effective_build_dir() : s.layout.out_dir;
        // 'clean' and 'rebuild' keep the timing history: exactly then every time is known
        Cache timings;
        if (!all)
        {
            timings = load_cache(s);
            for (auto& [output, entry] : timings.entries)
            {
                entry.mark_outdated();
            }
        }
        std::error_code ec;
        const auto removed = fs::remove_all(dir, ec);
        if (ec)
        {
            console().error("could not remove '" + display_path(dir) + "': " + ec.message());
            return false;
        }
        if (!timings.entries.empty())
        {
            timings.save(s.layout.cache_file());
        }
        console().println(console().green("✓ ") + "removed " + display_path(dir) + " (" + std::to_string(removed) +
                          " files)");
        return true;
    }

    // Whether a command of this build runs the executable `exe`, e.g. a code generator.
    bool is_tool(const Target& exe) const
    {
        const auto users = targets_where([&](const Target& t) {
            return std::any_of(t.commands().begin(), t.commands().end(),
                               [&](const Target::Command& c) { return c.tool.get() == &exe; });
        });
        return !users.empty();
    }

    // Builds and starts an executable. Returns its exit code.
    int cmd_run(const Session& s, const std::string& name)
    {
        std::shared_ptr<Target> target = name.empty() ? nullptr : targets_.find(name);
        if (name.empty())
        {
            auto exes = targets_where([](const Target& t) { return t.kind() == Kind::Executable; });
            if (exes.size() > 1)
            {
                std::erase_if(exes, [this](const auto& t) { return is_tool(*t); });
            }
            if (exes.size() != 1)
            {
                console().error(exes.empty() ? "no executable target to run"
                                             : "several executables, choose one: run " + join(names_of(exes), "|"));
                return 2;
            }
            target = exes[0];
        }
        if (!target || target->kind() != Kind::Executable)
        {
            console().error("'" + name + "' is not an executable target");
            return 2;
        }
        if (!cmd_build(s, {target}))
        {
            return 1;
        }
        const fs::path exe = s.layout.output(*target);
        std::vector<std::string> command = {display_path(exe)};
        append(command, cli_.options().run_args);
        console().println(console().dim("› " + join(command, " ")));
        std::fflush(stdout);
        command[0] = fs::absolute(exe).string();
        return run_interactive(command);
    }

    // Builds libraries and writes the flags their users need to a file. This is how
    // another build script uses this one, see Build::nobcpp().
    bool cmd_export(const Session& s, const std::vector<std::string>& args)
    {
        if (args.empty())
        {
            console().error("export requires an output file path: export <file> [targets...]");
            return false;
        }
        std::vector<std::shared_ptr<Target>> roots;
        if (args.size() > 1)
        {
            roots = lookup_targets({args.begin() + 1, args.end()}, /*prefer_exe=*/false);
        }
        else
        {
            roots = targets_where(
                [](const Target& t) { return t.kind() == Kind::StaticLib || t.kind() == Kind::SharedLib; });
            if (roots.empty())
            {
                roots = targets_where([](const Target& t) { return t.kind() == Kind::HeaderOnly && t.origin.empty(); });
            }
            if (roots.size() != 1)
            {
                console().error(roots.empty()
                                    ? "no library target to export"
                                    : "several library targets, specify .targets: " + join(names_of(roots), ", "));
                return false;
            }
        }
        if (!cmd_build(s, roots, /*update_compdb=*/false))
        {
            return false;
        }
        exported_flags(s, roots).save(args[0]);
        return true;
    }

    // What a program that links `roots` needs, with absolute paths.
    ImportedFlags exported_flags(const Session& s, const std::vector<std::shared_ptr<Target>>& roots)
    {
        const Toolchain& tc = toolchain();
        const std::vector<const Target*> targets = link_order(roots, /*with_shared_deps=*/true);
        ImportedFlags out;
        auto push_unique = [](std::vector<std::string>& to, const std::string& value) {
            if (!value.empty() && !contains(to, value))
            {
                to.push_back(value);
            }
        };
        // dependencies first, like the Planner merges them
        for (auto it = targets.rbegin(); it != targets.rend(); ++it)
        {
            const Flags& f = (*it)->public_flags;
            for (const auto* dirs : {&f.include_dirs, &f.system_include_dirs})
            {
                for (const auto& dir : *dirs)
                {
                    push_unique(out.includes, absolute_path(dir));
                }
            }
            for (const auto& define : f.defines)
            {
                push_unique(out.defines, define);
            }
            for (const auto& flag : f.compile_flags)
            {
                push_unique(out.compile, flag);
            }
        }
        // the built files, dependents before their dependencies
        std::set<std::string> rpaths;
        for (const Target* t : targets)
        {
            if (t->kind() == Kind::StaticLib || t->kind() == Kind::SharedLib)
            {
                const fs::path file = s.layout.link_file(*t);
                out.link.push_back(absolute_path(file));
                const std::string dir = absolute_path(file.parent_path());
                if (t->kind() == Kind::SharedLib && !target_windows && rpaths.insert(dir).second)
                {
                    out.link.push_back("-Wl,-rpath," + dir);
                }
            }
            for (const auto& object : t->objects())
            {
                out.link.push_back(absolute_path(object));
            }
        }
        // then the libraries and flags they need
        for (const Target* t : targets)
        {
            const Flags& f = t->public_flags;
            for (const auto& flag : f.link_flags)
            {
                out.link.push_back(tc.is_link_file(flag) && fs::exists(flag) ? absolute_path(flag) : flag);
            }
            if (!tc.msvc_like())
            {
                std::copy_if(f.compile_flags.begin(), f.compile_flags.end(), std::back_inserter(out.link),
                             compile_and_link_flag);
            }
            for (const auto& lib : f.libs)
            {
                out.link.push_back(tc.msvc_like() ? lib + ".lib" : "-l" + lib);
            }
        }
        return out;
    }

    bool cmd_compdb(const Session& s)
    {
        if (!prepare(s, {}))
        {
            return false;
        }
        write_compdb(plan(s, load_cache(s), {}));
        console().println(console().green("✓ ") + "wrote compile_commands.json");
        return true;
    }

    void cmd_stats(const Session& s)
    {
        deps_.resolve_cached_only();
        const Cache cache = load_cache(s);
        // the dependency graph, with the recorded durations as estimates
        reporter(s).stats(plan(s, cache, {}), cache, cli_.options().jobs);
    }

    void cmd_tree(const Session& session)
    {
        std::string out;
        std::set<const Target*> printed;
        std::vector<const Target*> parents;
        std::function<void(const Target&)> print = [&](const Target& t) {
            const std::string indent(parents.size() * 2, ' ');
            if (contains(parents, &t))
            {
                out += indent + console().red(t.name() + " (cycle)") + "\n";
                return;
            }
            printed.insert(&t);
            out += indent + tree_entry(session, t, indent + "  ");
            parents.push_back(&t);
            for (const auto& dep : t.deps())
            {
                print(*dep);
            }
            parents.pop_back();
        };
        std::set<const Target*> used;
        for (const auto& t : targets_.all())
        {
            for (const auto& dep : t->deps())
            {
                used.insert(dep.get());
            }
        }
        for (const auto& t : targets_.all())
        {
            if (!used.contains(t.get()))
            {
                print(*t);
            }
        }
        for (const auto& t : targets_.all())
        {
            if (!printed.contains(t.get())) // only reachable through a cycle
            {
                print(*t);
            }
        }
        console().print(out);
    }

    // A target of the tree: its name, what it is, and a line for every source.
    static std::string tree_entry(const Session& session, const Target& t, const std::string& indent)
    {
        auto& c = console();
        // paths in dependencies that may not be downloaded yet: "imgui/backends"
        auto deferred_paths = [&](Target::DeferredPath::Kind kind) {
            std::vector<std::string> paths;
            for (const auto& dp : t.deferred_paths())
            {
                if (dp.kind == kind)
                {
                    const fs::path& sub = dp.path.subpath();
                    paths.push_back(dp.path.fetched()->name() + (sub.empty() ? "" : "/" + display_path(sub)));
                }
            }
            return paths;
        };
        const Flags& f = t.public_flags;
        std::vector<std::string> where; // the output, or where an imported target comes from
        if (!t.origin.empty())
        {
            where.push_back(t.origin);
        }
        else if (t.kind() == Kind::HeaderOnly)
        {
            append(where, f.system_include_dirs);
        }
        else
        {
            where.push_back(display_path(session.layout.output(t)));
        }
        if (t.kind() == Kind::HeaderOnly)
        {
            append(where, f.include_dirs);
            append(where, deferred_paths(Target::DeferredPath::Kind::PublicInclude));
        }
        const char* kinds[] = {"executable", "static lib", "shared lib", t.origin.empty() ? "header only" : "imported"};
        std::string s = c.bold(t.name()) +
                        c.dim(" (" + std::string(kinds[static_cast<int>(t.kind())]) +
                              (where.empty() ? "" : " → " + join(where, ", ")) + ")") +
                        "\n";
        for (const auto& src : t.sources())
        {
            s += indent + display_path(src) + "\n";
        }
        for (const auto& src : deferred_paths(Target::DeferredPath::Kind::Sources))
        {
            s += indent + c.dim(src) + "\n";
        }
        return s;
    }
};

// Targets of a project that lives in another directory, e.g. a library used by several
// projects together with its own build logic. Relative paths given to its targets
// (sources, include directories, objects, copies) are relative to `root()`; command
// arguments are passed unchanged, use path() for them. The other project offers a
// function in a header, for example astra_build.hpp:
//
//     inline std::shared_ptr<nob::Target> add_astra(nob::Scope s)
//     {
//         auto lib = s.static_lib("astra", "src");
//         if (s.build().flag("openmp", true, "use OpenMP")) lib->flags.compile_flags.push_back("-fopenmp");
//         return lib;
//     }
//
// and calls add_astra(b.scope(".")) in its own nobcpp.cpp, while another project calls
// add_astra(b.scope("../ASTra")) (and lists "../ASTra/astra_build.hpp" in the deps of
// rebuild_self). Target names are shared by all scopes.
class Scope
{
  public:
    Scope(Build& build, fs::path root) : build_(build), root_(std::move(root).lexically_normal())
    {
    }

    Build& build() const
    {
        return build_;
    }

    const fs::path& root() const
    {
        return root_;
    }

    // A path inside the project, for command arguments, inputs and outputs.
    fs::path path(const fs::path& p) const
    {
        return p.is_absolute() ? p : (root_ / p).lexically_normal();
    }

    std::shared_ptr<Target> executable(const std::string& name, const PathArg& src_dir = {}) const
    {
        return build_.add_target(root_, name, Kind::Executable, src_dir);
    }

    std::shared_ptr<Target> static_lib(const std::string& name, const PathArg& src_dir = {}) const
    {
        return build_.add_target(root_, name, Kind::StaticLib, src_dir);
    }

    std::shared_ptr<Target> shared_lib(const std::string& name, const PathArg& src_dir = {}) const
    {
        return build_.add_target(root_, name, Kind::SharedLib, src_dir);
    }

    std::shared_ptr<Target> header_lib(const std::string& name, const PathArg& include_dir = {},
                                       bool system = false) const
    {
        return build_.add_header_lib(root_, name, include_dir, system);
    }

    std::shared_ptr<Target> custom(const std::string& name) const
    {
        return build_.add_custom(root_, name);
    }

  private:
    Build& build_;
    fs::path root_;
};

inline Scope Build::scope(const fs::path& root)
{
    return Scope(*this, root);
}

} // namespace nob