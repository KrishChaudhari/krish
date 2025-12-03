package base;

import utils.ExtentManager;
import utils.ScreenshotUtil;
import config.ConfigReader;
import factory.DriverFactory;
import com.aventstack.extentreports.ExtentReports;
import com.aventstack.extentreports.ExtentTest;

import java.lang.reflect.Method;
import org.apache.log4j.Logger;
import org.openqa.selenium.JavascriptExecutor;
import org.openqa.selenium.WebDriver;
import org.testng.ITestResult;
import org.testng.annotations.*;

import java.time.Duration;

public class BaseTest {
    protected WebDriver driver;
    protected static ExtentReports report;
    protected ExtentTest test;
    private static final Logger log = Logger.getLogger(BaseTest.class);

    // Before all tests: start ExtentReports
    @BeforeSuite(alwaysRun = true)
    public void startReport() {
        if (report == null) {
            report = ExtentManager.getReport();
            log.info("ExtentReports initialized");
        }
    }

    // Before each test: setup driver and navigate to base URL
    @BeforeMethod(alwaysRun = true)
    @Parameters({"browser"})
    public void setUp(@Optional("chrome") String browser, Method method) {
        String testName = method.getDeclaringClass().getSimpleName() + " :: " + method.getName();
        test = report.createTest(testName);
        log.info("Starting test: " + testName);

        driver = DriverFactory.initDriver(browser);
        driver.manage().timeouts().implicitlyWait(Duration.ofSeconds(10));
        driver.manage().window().maximize();

        String baseUrl = ConfigReader.getProperty("baseUrl");
        driver.get(baseUrl);
        waitForPageLoad();
    }

    // After each test: log result, take screenshot if failed, quit driver
    @AfterMethod(alwaysRun = true)
    public void tearDown(ITestResult result) {
        try {
            if (result.getStatus() == ITestResult.FAILURE) {
                String screenshotPath = ScreenshotUtil.captureScreenshot(driver, result.getName());
                test.fail("Test Failed: " + result.getThrowable());
                test.addScreenCaptureFromPath(screenshotPath);
            } else if (result.getStatus() == ITestResult.SUCCESS) {
                test.pass("Test Passed");
            } else if (result.getStatus() == ITestResult.SKIP) {
                test.skip("Test Skipped: " + result.getThrowable());
            }
        } finally {
            if (driver != null) {
                driver.quit();
                log.info("Driver quit");
            }
        }
    }

    // After all tests: flush ExtentReports
    @AfterSuite(alwaysRun = true)
    public void flushReport() {
        if (report != null) {
            report.flush();
            log.info("ExtentReports flushed");
        }
    }

    // Wait until page load is complete
    protected void waitForPageLoad() {
        new org.openqa.selenium.support.ui.WebDriverWait(driver, Duration.ofSeconds(30))
            .until(webDriver -> ((JavascriptExecutor) webDriver)
            .executeScript("return document.readyState").equals("complete"));
    }
}
