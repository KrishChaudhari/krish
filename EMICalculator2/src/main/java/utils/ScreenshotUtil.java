package utils;

import org.openqa.selenium.*;
import org.apache.commons.io.FileUtils;
import org.apache.log4j.Logger;
import java.io.File;
import java.io.IOException;
import config.ConfigReader;

public class ScreenshotUtil {
    private static final Logger log = Logger.getLogger(ScreenshotUtil.class);

    // Capture screenshot and save with test name
    public static String captureScreenshot(WebDriver driver, String testName) {
        String screenshotDir = ConfigReader.getProperty("screenshotPath");
        String filePath = screenshotDir + File.separator + testName + ".png";
        try {
            File src = ((TakesScreenshot) driver).getScreenshotAs(OutputType.FILE);
            File dest = new File(filePath);
            dest.getParentFile().mkdirs();
            FileUtils.copyFile(src, dest);
            log.info("Screenshot saved: " + filePath);
        } catch (IOException e) {
            log.error("Failed to capture screenshot", e);
        }
        return filePath;
    }
}
