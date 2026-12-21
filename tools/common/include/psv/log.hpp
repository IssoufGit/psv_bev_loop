// Where the library's messages go: the command-line tools print them, the Python module
// forwards them to Python (C++ std::cout does not appear in a Jupyter notebook).
#pragma once

#include <functional>
#include <string>

namespace psv {

struct Log {
    std::function<void(const std::string&)> info;    // progress and results, one line each
    std::function<void(const std::string&)> warning; // problems that do not stop the run

    void say(const std::string& line) const {
        if (info)
            info(line);
    }
    void warn(const std::string& line) const {
        if (warning)
            warning(line);
    }
};

// info to std::cout, warning to std::cerr with a "warning: " prefix.
Log consoleLog();

} // namespace psv
